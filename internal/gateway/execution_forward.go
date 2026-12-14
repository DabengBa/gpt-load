package gateway

import (
	"context"
	"fmt"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/metrics"
	"gpt-load/internal/platform/redact"
	"gpt-load/internal/protocol"
	"gpt-load/internal/usage"
	"io"
	"net/http"
	"time"
)

// ExecutionForwarder adapts the provider-neutral executor to the gateway's
// downstream commit boundary while the handler orchestration remains intact.
type ExecutionForwarder struct {
	executor          execution.Executor
	representation    *responseProcessor
	usageCapture      *usageCaptureBoundary
	writeTimeout      time.Duration
	heartbeatInterval time.Duration
}

func NewExecutionForwarder(executor execution.Executor) *ExecutionForwarder {
	return &ExecutionForwarder{
		executor: executor, representation: &responseProcessor{redactor: redact.New()},
		usageCapture:      newUsageCaptureBoundary(),
		writeTimeout:      downstreamWriteTimeout,
		heartbeatInterval: 15 * time.Second,
	}
}

func (forwarder *ExecutionForwarder) OpenWebsocket(ctx context.Context, input ForwardInput) (execution.WebsocketSession, execution.WebsocketResult) {
	spec, err := newExecutionAttemptSpec(input)
	if forwarder != nil && err == nil {
		if opener, ok := forwarder.executor.(execution.WebsocketOpener); ok {
			return opener.OpenWebsocket(ctx, spec)
		}
	}
	return nil, execution.WebsocketResult{DispatchState: execution.DispatchNotSent, Error: &execution.ErrorEvidence{
		Kind: execution.ErrorKindInvalidRequest, OriginHint: execution.ErrorOriginInternal,
		ScopeHint: execution.ErrorScopeRequest, Code: "websocket_not_supported", Summary: "Native WebSocket is not supported.",
	}}
}

func (forwarder *ExecutionForwarder) Forward(
	ctx context.Context,
	input ForwardInput,
) UpstreamResult {
	spec, err := newExecutionAttemptSpec(input)
	if err != nil || forwarder == nil || forwarder.executor == nil {
		return executionInputFailure(err)
	}
	executionResult := forwarder.executor.Execute(ctx, spec)
	if err := executionResult.Validate(); err != nil {
		return invalidExecutionAttemptResult(executionResult)
	}
	result := upstreamFromExecutionResult(ctx, input, executionResult)
	result = classifyGatewayFailureEvidence(result)

	result = forwarder.prepareBufferedResult(input, result)
	nativeEncoded := isCompressedNativeUnary(input, executionResult.Header)
	if (nativeEncoded || input.ClientProtocol == protocol.OpenAIImages ||
		embeddingsProtocol(input.ClientProtocol) || input.ClientProtocol == protocol.Rerank) && input.ObserveUsage &&
		result.HasResponse() && result.StatusCode >= http.StatusOK &&
		result.StatusCode < http.StatusMultipleChoices &&
		executionResult.Usage == nil && result.Usage.State == usage.StateMissing && forwarder.usageCapture != nil {
		result.Usage = forwarder.usageCapture.extractNonStreamingPlain(
			input.Dialect,
			result.ClassificationBody,
		)
	}
	if nativeEncoded && result.Err == nil {
		observeUnaryChatFailure(input.ClientProtocol, &result)
	}
	if embeddingsProtocol(input.ClientProtocol) && result.Err == nil &&
		result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices {
		result.ClassificationBody = nil
	}
	return result
}

func invalidExecutionAttemptResult(result execution.AttemptResult) UpstreamResult {
	dispatchState := execution.DispatchNotSent
	if result.DispatchState == execution.DispatchLocal {
		dispatchState = execution.DispatchLocal
	} else if result.DispatchState == execution.DispatchMaybeSent ||
		result.ResponseStarted || result.StatusCode != 0 || len(result.Header) > 0 || len(result.Body) > 0 {
		dispatchState = execution.DispatchMaybeSent
	}
	evidence := execution.ErrorEvidence{
		Kind:         execution.ErrorKindInternal,
		OriginHint:   execution.ErrorOriginInternal,
		ScopeHint:    execution.ErrorScopeRequest,
		Code:         "attempt_result_contract_invalid",
		Summary:      "Attempt executor returned an invalid result.",
		ReplaySafety: execution.ReplaySafetyUnknown,
	}
	return UpstreamResult{
		Err:            fmt.Errorf("%w: invalid attempt executor result", ErrUpstreamProtocol),
		RequestWritten: dispatchState == execution.DispatchMaybeSent,
		DispatchState:  dispatchState,
		ExecutionError: &evidence,
		ErrorSummary:   evidence.Summary,
		Usage:          usage.Result{State: usage.StateNotApplicable},
	}
}

func (forwarder *ExecutionForwarder) ForwardStream(
	ctx context.Context,
	input ForwardInput,
	downstream http.ResponseWriter,
) UpstreamResult {
	if input.BufferedStream {
		return forwarder.forwardBufferedStream(ctx, input, downstream)
	}
	return forwarder.forwardStream(ctx, input, downstream)
}

func (forwarder *ExecutionForwarder) forwardStream(
	ctx context.Context,
	input ForwardInput,
	downstream http.ResponseWriter,
) UpstreamResult {
	spec, err := newExecutionAttemptSpec(input)
	if err != nil || forwarder == nil || forwarder.executor == nil || downstream == nil {
		return executionInputFailure(err)
	}

	writeTimeout := forwarder.writeTimeout
	if writeTimeout <= 0 {
		writeTimeout = downstreamWriteTimeout
	}
	controller := newStreamWriteController(downstream, writeTimeout)
	defer func() { _ = controller.clear() }()
	usageCapture := forwarder.usageCapture
	if usageCapture == nil {
		usageCapture = newUsageCaptureBoundary()
	}
	streamEvents := newStreamEventObserver(
		input.Dialect,
		usageCapture.newStreamForRequest(input.Dialect, input.ObserveUsage),
		input.BufferedStream,
	)
	redactor := redact.New()
	if forwarder.representation != nil && forwarder.representation.redactor != nil {
		redactor = forwarder.representation.redactor
	}
	summarySecrets := resolvedErrorSummarySecretValues(
		input.APIKey,
		input.Group.HeaderRules,
		input.CredentialSecrets...,
	)
	credentialSecrets := append([]string(nil), input.CredentialSecrets...)
	if input.APIKey != "" {
		credentialSecrets = append(credentialSecrets, input.APIKey)
	}
	started := time.Now()
	var generated, received bool
	streamBuffer := newSSEEventObservationBuffer(execution.SSEEventLimit(input.ClientProtocol), func(
		event dialect.StreamEvent,
		genericProviderError bool,
	) (bool, error) {
		input.providerFeedback.observeProviderPayload()

		if input.ClientProtocol == protocol.OpenAIImages &&
			imagesCredentialLiteralsRemain(event.Payload, credentialSecrets) {
			return false, fmt.Errorf("%w: credential remains in response event", ErrUpstreamProtocol)
		}
		wasTerminal := streamEvents.sawTerminal
		providerError, err := streamEvents.classify(event, genericProviderError)
		if err != nil {
			return false, err
		}
		if !wasTerminal && !providerError && !generated && metrics.IsGenerationEvent(event.Name, event.Payload) {
			generated = true
			sharedGatewayMetrics().streamGenerationEvent(started, time.Now())
		}
		if !wasTerminal && !providerError && input.OnResponse != nil {
			observed := event.Payload
			if input.ClientProtocol != protocol.GeminiInteractions {
				object, err := decodeResponsesStoreObject(event.Payload)
				if err != nil {
					return false, err
				}
				response, exists := object["response"]
				if !exists {
					return false, nil
				}
				observed = response
			}
			if err := input.OnResponse(observed); err != nil {
				return false, err
			}
			if input.ClientProtocol == protocol.GeminiInteractions && event.Name == "interaction.created" &&
				input.OnFirstResponse != nil {
				// The ownership observer runs before this notification, so a live
				// stream can be paused here and still be retrievable by GET.
				input.OnFirstResponse()
			}
		}
		if !wasTerminal {
			streamEvents.observeUsageEvent(event)
			if providerError {
				streamEvents.observeError(
					event.Payload,
					summarizeErrorBody(
						redactor,
						event.Payload,
						fixedErrorSummary("upstream_sse_error"),
						summarySecrets...,
					),
				)
			}
		}
		return !wasTerminal && streamEvents.sawTerminal, nil
	})
	var responsesStoreBuffer *statelessResponsesSSEBuffer
	if input.ResponsesStoreDowngraded {
		responsesStoreBuffer = newStatelessResponsesSSEBuffer()
	}
	// The framing normalizer is enabled only for the buffered OpenAI Responses
	// wire. It rewrites the final forwardData bytes after the existing store
	// rewrite and observation buffering, and before anything reaches the spool.
	var responsesFraming *responsesSSEFramingNormalizer
	if responsesSSEFramingEnabled(input) {
		responsesFraming = newResponsesSSEFramingNormalizer(execution.SSEEventLimit(input.ClientProtocol))
	}

	var (
		ready         *execution.StreamEvent
		committed     bool
		firstResponse bool
		downstreamErr error
		errorBody     []byte
		streamUsage   *execution.UsageEvidence
	)
	sink := func(event execution.StreamEvent) error {
		if err := event.Validate(); err != nil {
			downstreamErr = fmt.Errorf("%w: invalid execution stream event", ErrUpstreamProtocol)
			return downstreamErr
		}
		switch event.Kind {
		case execution.StreamEventReady:
			copy := event.Clone()
			if copy.StatusCode >= http.StatusOK && copy.StatusCode < http.StatusMultipleChoices {
				if err := validateStreamContentEncoding(copy.Header); err != nil {
					downstreamErr = err
					return err
				}
				copy.Header = normalizeStreamResponseHeaders(
					sanitizeForwardResponseHeaders(copy.Header, input),
				)
			} else {
				copy.Header = sanitizeForwardResponseHeaders(copy.Header, input)
			}
			ready = &copy
			// Response metadata proves the attempt reached provider dispatch, which
			// is what authorizes the buffered heartbeat before the first byte.
			markDownstreamDispatched(downstream)
			return nil
		case execution.StreamEventUsage:
			if event.Usage != nil {
				copy := event.Usage.Clone()
				streamUsage = &copy
			}
			return nil
		case execution.StreamEventData:
			if !received && len(event.Data) > 0 {
				received = true
				sharedGatewayMetrics().streamFirstByte(started, time.Now())
			}
			if ready == nil {
				downstreamErr = fmt.Errorf("%w: execution data arrived before response metadata", ErrUpstreamProtocol)
				return downstreamErr
			}
			if ready.StatusCode < http.StatusOK || ready.StatusCode >= http.StatusMultipleChoices {
				errorBody = appendExecutionErrorBody(errorBody, event.Data)
				return nil
			}
			observedData := event.Data
			if responsesStoreBuffer != nil {
				observedData, err = responsesStoreBuffer.push(event.Data)
				if err != nil {
					downstreamErr = executionStreamProtocolFailure(err)
					return downstreamErr
				}
				if len(observedData) == 0 {
					return nil
				}
			}
			completeData, terminalInChunk, err := streamBuffer.push(observedData)
			if err != nil {
				downstreamErr = executionStreamProtocolFailure(err)
				return downstreamErr
			}
			forwardData := observedData
			if input.ClientProtocol == protocol.OpenAIImages || responsesStoreBuffer != nil || input.OnResponse != nil {
				forwardData = completeData
				if len(forwardData) == 0 {
					return nil
				}
			}
			if responsesFraming != nil {
				// A recoverable event/data gap is merged into one block here; an
				// unprovable framing is a protocol failure, never a downstream write
				// failure merely because it was discovered on the release path.
				normalized, framingErr := responsesFraming.push(forwardData)
				if framingErr != nil {
					downstreamErr = executionStreamProtocolFailure(framingErr)
					return downstreamErr
				}
				forwardData = normalized
				if len(forwardData) == 0 {
					return nil
				}
			}
			if !committed {
				if !firstResponse {
					firstResponse = true
					if input.OnFirstResponse != nil {
						input.OnFirstResponse()
					}
				}
				if streamEvents.firstEventWasProviderError() {
					errorBody = appendExecutionErrorBody(errorBody, forwardData)
					return nil
				}
				committed = true
				writeStarted := input.providerFeedback.beginDownstreamWrite(input.BufferedStream)
				err := commitStream(controller, ready.StatusCode, ready.Header, forwardData)
				input.providerFeedback.endDownstreamWrite(writeStarted)
				if err != nil {
					downstreamErr = err
					return err
				}
				if input.OnStreamReady != nil {
					input.OnStreamReady()
				}
				if terminalInChunk {
					streamEvents.markTerminalForwarded()
				}
				return nil
			}
			writeStarted := input.providerFeedback.beginDownstreamWrite(input.BufferedStream)
			written, err := controller.write(forwardData)
			if err != nil {
				input.providerFeedback.endDownstreamWrite(writeStarted)
				downstreamErr = &streamFailure{
					kind: streamFailureDownstreamWrite,
					err:  fmt.Errorf("write execution stream: %w", err),
				}
				return downstreamErr
			}
			if written != len(forwardData) {
				input.providerFeedback.endDownstreamWrite(writeStarted)
				downstreamErr = &streamFailure{
					kind: streamFailureDownstreamWrite,
					err:  fmt.Errorf("write execution stream: %w", io.ErrShortWrite),
				}
				return downstreamErr
			}
			err = controller.flush()
			input.providerFeedback.endDownstreamWrite(writeStarted)
			if err != nil {
				downstreamErr = &streamFailure{
					kind: streamFailureDownstreamWrite,
					err:  fmt.Errorf("flush execution stream: %w", err),
				}
				return downstreamErr
			}
			if terminalInChunk {
				streamEvents.markTerminalForwarded()
			}
			return nil
		default:
			downstreamErr = fmt.Errorf("%w: unsupported execution stream event", ErrUpstreamProtocol)
			return downstreamErr
		}
	}

	terminal := forwarder.executor.ExecuteStream(ctx, spec, sink)
	if err := terminal.Validate(); err != nil {
		terminal = invalidExecutionStreamResult(terminal, ready, committed)
	}
	if downstreamErr == nil && terminal.Error == nil {
		if responsesFraming != nil {
			// Finish the framing before the observation buffer validates EOF, so
			// any unprovable trailing framing fails before payload release.
			remaining, framingErr := responsesFraming.finish()
			if framingErr != nil {
				downstreamErr = executionStreamProtocolFailure(framingErr)
			} else {
				if len(remaining) > 0 && input.providerFeedback != nil {
					input.providerFeedback.observeProviderPayload()
				}
				writeStarted := input.providerFeedback.beginDownstreamWrite(input.BufferedStream)
				committed, downstreamErr = writeResponsesFramingRemainder(
					controller, ready, remaining, committed, input.OnStreamReady,
				)
				input.providerFeedback.endDownstreamWrite(writeStarted)
			}
		}
		if downstreamErr == nil {
			if responsesStoreBuffer != nil {
				if err := responsesStoreBuffer.finish(); err != nil {
					downstreamErr = executionStreamProtocolFailure(err)
				}
			}
			if downstreamErr == nil {
				if err := streamBuffer.finish(); err != nil {
					downstreamErr = executionStreamProtocolFailure(err)
				} else if err := streamEvents.validateEOF(); err != nil {
					downstreamErr = err
				}
			}
		}
	}
	input.providerFeedback.complete()
	capturedUsage := streamEvents.finalizeUsage()
	result := upstreamFromExecutionStreamResult(ctx, input, terminal, streamUsage)
	result = classifyGatewayFailureEvidence(result)
	if input.ObserveUsage && input.ClientProtocol == protocol.Anthropic &&
		input.RouteMode == execution.RouteNative && capturedUsage.State != usage.StateMissing {
		// 原生 Anthropic 流以实际事件为用量依据。SDK 的最大值合并会丢失
		// 输入修正、明确的零、缓存 TTL 明细，以及流是否完整结束的信息。
		result.Usage = capturedUsage
	} else {
		// 未采集到用量时，保留执行层已经取得的证据。
		result.Usage = preferCapturedStreamUsage(result.Usage, capturedUsage)
	}
	result.Committed = committed
	result.HTTPCommitted = committed
	result.PayloadReleased = committed
	result.BufferedStream = false
	if len(errorBody) > 0 {
		result.Body = append([]byte(nil), errorBody...)
		result.ClassificationBody = append([]byte(nil), errorBody...)
	}
	if downstreamErr != nil {
		result.Err = downstreamErr
	}
	if committed {
		result.Stream = executionStreamObservation(ctx, terminal, downstreamErr, streamEvents)
	} else if ready != nil {
		result.StatusCode = ready.StatusCode
		result.Header = ready.Header.Clone()
		result.ResponseStarted = true
		result.UpstreamRequestID = ready.UpstreamRequestID
	}
	if !committed && streamEvents.firstEventWasProviderError() {
		summary := streamEvents.firstSummary
		if summary == "" {
			summary = fixedErrorSummary("upstream_sse_error")
		}
		result.ProviderErrorBeforeCommit = true
		result.ErrorSummary = summary
		result.ExecutionError = firstStreamErrorEvidence(
			streamEvents.firstErrorPayload,
			result.ExecutionError,
			result.StatusCode,
			result.UpstreamRequestID,
			summary,
			redactor,
			summarySecrets,
		)
	}
	if !committed && result.HasResponse() && !result.ProviderErrorBeforeCommit {
		result = forwarder.prepareBufferedResult(input, result)
	}
	return result
}
