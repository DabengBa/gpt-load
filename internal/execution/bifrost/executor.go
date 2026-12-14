package bifrost

import (
	"context"
	"encoding/json"
	"net/http"
	"time"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/execution/geminiembedding"
	"gpt-load/internal/protocol"
	"gpt-load/internal/reasoning"
)

const (
	openAIChatPath             = "/v1/chat/completions"
	modelTraceReasoningEffort  = "low"
	defaultRequestBudget       = 5 * time.Minute
	streamingSDKIdleGuardGrace = time.Second
)

type preparedAttempt struct {
	provider           schemas.ModelProvider
	mode               channel.RouteMode
	upstreamProtocol   protocol.Protocol
	request            *schemas.BifrostChatRequest
	embeddingRequest   *schemas.BifrostEmbeddingRequest
	responsesRequest   *schemas.BifrostResponsesRequest
	responsesRetrieve  *schemas.BifrostResponsesRetrieveRequest
	responsesDelete    *schemas.BifrostResponsesDeleteRequest
	responsesCancel    *schemas.BifrostResponsesCancelRequest
	countTokensRequest *schemas.BifrostResponsesRequest
	listModelsRequest  *schemas.BifrostListModelsRequest
	passthrough        *schemas.BifrostPassthroughRequest
	typedURL           string
	clientProtocol     protocol.Protocol
	directKey          schemas.Key
	secrets            []string
	// embeddingConversion 记录 OpenAI Embeddings → Gemini 转换回写响应所需的信息。
	embeddingConversion *geminiembedding.Conversion
}

type unarySDKResult struct {
	response *schemas.BifrostChatResponse
	err      *schemas.BifrostError
}

type embeddingSDKResult struct {
	response *schemas.BifrostEmbeddingResponse
	err      *schemas.BifrostError
}

type streamSDKResult struct {
	stream chan *schemas.BifrostStreamChunk
	err    *schemas.BifrostError
}

// Execute executes one non-streaming attempt.
func (r *Runtime) Execute(parent context.Context, spec execution.AttemptSpec) (result execution.AttemptResult) {
	spec = withUserAgent(spec)
	state := &unaryExecutionState{spec: spec}
	defer state.normalizeResult(r, &result)
	prepared, preflightError := r.prepare(spec, false)
	if preflightError != nil {
		state.prepared = prepared
		return *preflightError
	}
	state.prepared = prepared
	state.rawProbePassthrough = (spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace) && prepared.passthrough != nil
	defer state.finalizeResult(&result)
	return r.dispatchUnary(parent, state)
}

type unaryExecutionState struct {
	spec                execution.AttemptSpec
	prepared            preparedAttempt
	rawProbePassthrough bool
	appliedReasoning    *reasoning.Config
}

func (state *unaryExecutionState) normalizeResult(r *Runtime, result *execution.AttemptResult) {
	normalizeImagesAttemptResult(state.spec, result)
	normalizeEmbeddingsAttemptResult(state.spec, result)
	normalizeRerankAttemptResult(state.spec, result)
	normalizeProbeAttemptResult(state.spec, result, state.rawProbePassthrough)
	normalizeDiagnosticAttemptResult(state.spec, result, state.rawProbePassthrough)
	markProbeRouteEvidence(state.spec, state.prepared, result)
	if r.providerKind(state.spec) == channel.ProviderMultiProtocolGateway {
		normalizeGatewayProtocolProbeResult(state.spec, result)
	}
}

func (state *unaryExecutionState) finalizeResult(result *execution.AttemptResult) {
	if result.AppliedReasoning == nil {
		result.AppliedReasoning = state.appliedReasoning
	}
	result.UpstreamProtocol = state.prepared.upstreamProtocol
	if result.Error != nil && execution.UpstreamCountTokensUnsupported(
		state.spec.Operation,
		result.Error.StatusCode,
		result.Error.Type,
		result.Error.Code,
	) {
		result.Error.Hint = execution.FailureHintRequestRejected
	}
}

func (r *Runtime) dispatchUnary(parent context.Context, state *unaryExecutionState) execution.AttemptResult {
	spec, prepared := state.spec, state.prepared
	if prepared.embeddingRequest != nil {
		return r.executeEmbedding(parent, spec, prepared)
	}
	if prepared.passthrough != nil {
		return r.executePassthrough(parent, spec, prepared)
	}
	if prepared.countTokensRequest != nil {
		return r.executeCountTokens(parent, spec, prepared)
	}
	if prepared.responsesRequest != nil {
		return r.executeConvertedResponses(parent, spec, prepared)
	}
	if prepared.responsesRetrieve != nil || prepared.responsesDelete != nil || prepared.responsesCancel != nil {
		return r.executeConvertedResponsesLifecycle(parent, spec, prepared)
	}
	if prepared.listModelsRequest != nil {
		return r.executeListModels(parent, spec, prepared)
	}

	requestContext, requestCancel := boundedRequestContext(parent, spec.Timeouts.Request)
	defer requestCancel()
	callContext, callCancel := context.WithCancel(requestContext)
	defer callCancel()

	bifrostContext := r.newSDKContext(callContext, spec, prepared.directKey)
	enableConvertedWireCapture(bifrostContext, prepared)
	setTypedRequestURL(bifrostContext, prepared.typedURL)
	outcomeChannel := make(chan unarySDKResult, 1)
	go func() {
		response, bifrostError := r.core.ChatCompletionRequest(bifrostContext, prepared.request)
		outcomeChannel <- unarySDKResult{response: response, err: bifrostError}
	}()

	var outcome unarySDKResult
	select {
	case outcome = <-outcomeChannel:
		if requestContext.Err() != nil {
			return unaryContextFailure(requestContext, false)
		}
	case <-callContext.Done():
		return unaryContextFailure(requestContext, false)
	}

	if outcome.err != nil {
		captureAppliedReasoning(&outcome.err.ExtraFields.RawRequest, &state.appliedReasoning)
		var result execution.AttemptResult
		if prepared.mode == channel.RouteConverted {
			result = convertedUnaryErrorResult(outcome.err, bifrostContext, prepared.secrets)
		} else {
			result = unaryErrorResult(outcome.err, bifrostContext, prepared.secrets)
		}
		markBifrostRawResponseEvidence(spec, &result, outcome.err)
		return result
	}
	return finalizeUnaryChat(state, outcome, bifrostContext)
}

func finalizeUnaryChat(
	state *unaryExecutionState,
	outcome unarySDKResult,
	bifrostContext *schemas.BifrostContext,
) execution.AttemptResult {
	spec, prepared := state.spec, state.prepared
	if outcome.response != nil {
		captureAppliedReasoning(&outcome.response.ExtraFields.RawRequest, &state.appliedReasoning)
		if spec.Operation == execution.OperationProbe && prepared.upstreamProtocol == spec.ClientProtocol &&
			outcome.response.ExtraFields.RawResponse != nil {
			rawBody, marshalErr := json.Marshal(outcome.response.ExtraFields.RawResponse)
			if marshalErr != nil {
				return startedUnaryFailure(
					http.StatusOK,
					responseHeaders(outcome.response.ExtraFields.ProviderResponseHeaders, bifrostContext, false),
					execution.ErrorKindInternal,
					"encode upstream probe response evidence",
				)
			}
			if extraction := probeAnswerPresent(spec.ClientProtocol, rawBody, state.rawProbePassthrough); !extraction.valid {
				return startedUnaryFailure(
					http.StatusOK,
					responseHeaders(outcome.response.ExtraFields.ProviderResponseHeaders, bifrostContext, false),
					execution.ErrorKindProvider,
					"upstream returned invalid generated text evidence for the probe",
				)
			}
		}
	}
	if failure := largeUnaryResponseFailure(bifrostContext); failure != nil {
		return *failure
	}
	if outcome.response == nil {
		return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned no response")
	}
	body, usageEvidence, err := encodeChatResponse(outcome.response)
	if err != nil {
		return startedUnaryFailure(
			http.StatusOK,
			responseHeaders(outcome.response.ExtraFields.ProviderResponseHeaders, bifrostContext, false),
			execution.ErrorKindInternal,
			"encode upstream response",
		)
	}
	headers := responseHeaders(outcome.response.ExtraFields.ProviderResponseHeaders, bifrostContext, false)
	if needsClientModelAlias(spec) {
		body, err = rewriteClientResponseModel(spec.ClientProtocol, body, spec.ClientModel)
		if err != nil {
			return startedUnaryFailure(http.StatusOK, headers, execution.ErrorKindInternal, "rewrite converted response model")
		}
	}
	requestID := upstreamRequestID(headers)
	return execution.AttemptResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        http.StatusOK,
		Header:            headers,
		Body:              body,
		Model:             outcome.response.Model,
		UpstreamRequestID: requestID,
		Usage:             usageEvidence,
	}
}

// ExecuteStream executes one streaming attempt and emits ordered events synchronously.
func (r *Runtime) ExecuteStream(
	parent context.Context,
	spec execution.AttemptSpec,
	sink execution.StreamSink,
) (result execution.StreamResult) {
	spec = withUserAgent(spec)
	var prepared preparedAttempt
	defer func() {
		normalizeImagesStreamResult(spec, &result)
		markProbeRouteEvidence(spec, prepared, &execution.AttemptResult{StatusCode: result.StatusCode, Error: result.Error})
	}()
	if sink == nil {
		return notSentStreamFailure(execution.ErrorKindInvalidRequest, "stream sink is required")
	}
	var preflightError *execution.AttemptResult
	prepared, preflightError = r.prepare(spec, true)
	if preflightError != nil {
		return streamFromAttemptFailure(*preflightError)
	}
	var appliedReasoning *reasoning.Config
	defer func() {
		if result.AppliedReasoning == nil {
			result.AppliedReasoning = appliedReasoning
		}
		result.UpstreamProtocol = prepared.upstreamProtocol
	}()
	if prepared.passthrough != nil {
		return r.executeNativeStream(parent, spec, prepared, sink)
	}
	if prepared.countTokensRequest != nil {
		return streamFromAttemptFailure(notSentUnaryFailure(
			execution.ErrorKindInvalidRequest,
			"count tokens does not support streaming",
		))
	}
	if prepared.request != nil && prepared.upstreamProtocol == protocol.Anthropic {
		// SDK 的 Chat 流会丢弃 message_delta；借用保留原始事件的读取路径，
		// 请求仍按原有 Chat builder 生成，客户端仍使用原有 Anthropic→Chat 转换。
		prepared.responsesRequest = prepared.request.ToResponsesRequest()
	}
	if prepared.responsesRequest != nil {
		return r.executeConvertedResponsesStream(parent, spec, prepared, sink)
	}

	requestContext, requestCancel := streamRequestContext(parent, spec.Timeouts.StreamTotal)
	defer requestCancel()
	callContext, callCancel := context.WithCancel(requestContext)
	defer callCancel()
	preResponse := startPreResponseGate(callCancel, spec.Timeouts)
	defer preResponse.stop()

	bifrostContext := r.newStreamingSDKContext(callContext, spec, prepared.directKey)
	enableConvertedWireCapture(bifrostContext, prepared)
	setTypedRequestURL(bifrostContext, prepared.typedURL)
	outcomeChannel := make(chan streamSDKResult, 1)
	go func() {
		stream, bifrostError := r.core.ChatCompletionStreamRequest(bifrostContext, prepared.request)
		outcomeChannel <- streamSDKResult{stream: stream, err: bifrostError}
	}()

	var outcome streamSDKResult
	select {
	case outcome = <-outcomeChannel:
		if preResponse.expired() || requestContext.Err() != nil {
			return streamContextFailure(requestContext, preResponse.expired(), false, nil, "", "", nil)
		}
	case <-callContext.Done():
		return streamContextFailure(requestContext, preResponse.expired(), false, nil, "", "", nil)
	}
	if outcome.err != nil {
		preResponse.stop()
		captureAppliedReasoning(&outcome.err.ExtraFields.RawRequest, &appliedReasoning)
		var result execution.StreamResult
		if prepared.mode == channel.RouteConverted {
			result = convertedStreamErrorResult(outcome.err, bifrostContext, prepared.secrets, false, 0, nil, "", nil)
		} else {
			result = streamErrorResult(outcome.err, bifrostContext, prepared.secrets, false, 0, nil, "", nil)
		}
		markPromotedStreamRejectionReplaySafe(&result)
		markBifrostRawResponseEvidenceStream(spec, &result, outcome.err)
		return result
	}
	if outcome.stream == nil {
		return attemptedStreamFailure(execution.ErrorKindInternal, "execution runtime returned no stream")
	}

	headers := responseHeaders(nil, bifrostContext, true)
	requestID := upstreamRequestID(headers)
	ready := execution.StreamEvent{
		Sequence:          1,
		Kind:              execution.StreamEventReady,
		StatusCode:        http.StatusOK,
		Header:            headers.Clone(),
		UpstreamRequestID: requestID,
	}
	if err := sink(ready); err != nil {
		callCancel()
		return streamSinkFailure(headers, requestID, "", nil)
	}

	sequence := uint64(1)
	model := ""
	var usageEvidence *execution.UsageEvidence
	idleTimer := newIdleTimer(spec.Timeouts.StreamIdle)
	defer idleTimer.stop()

	for {
		select {
		case <-callContext.Done():
			return streamContextFailure(requestContext, preResponse.expired(), true, headers, requestID, model, usageEvidence)
		case <-requestContext.Done():
			callCancel()
			return streamContextFailure(requestContext, false, true, headers, requestID, model, usageEvidence)
		case <-idleTimer.channel():
			callCancel()
			return streamContextFailure(requestContext, true, true, headers, requestID, model, usageEvidence)
		case chunk, open := <-outcome.stream:
			idleTimer.pause()
			if preResponse.expired() {
				return streamContextFailure(requestContext, true, true, headers, requestID, model, usageEvidence)
			}
			if requestContext.Err() != nil {
				callCancel()
				return streamContextFailure(requestContext, false, true, headers, requestID, model, usageEvidence)
			}
			if !open {
				if streamDeadlineExceeded(requestContext) {
					return streamContextFailure(requestContext, false, true, headers, requestID, model, usageEvidence)
				}
				if !sdkStreamEndedNormally(bifrostContext) {
					return terminatedStreamFailure(headers, requestID, model, usageEvidence)
				}
				sequence++
				if err := sink(execution.StreamEvent{
					Sequence: sequence,
					Kind:     execution.StreamEventData,
					Data:     []byte("data: [DONE]\n\n"),
				}); err != nil {
					callCancel()
					return streamSinkFailure(headers, requestID, model, usageEvidence)
				}
				return execution.StreamResult{
					DispatchState:     execution.DispatchMaybeSent,
					ResponseStarted:   true,
					StatusCode:        http.StatusOK,
					Header:            headers,
					Model:             model,
					UpstreamRequestID: requestID,
					Usage:             usageEvidence,
				}
			}
			if chunk == nil {
				callCancel()
				return streamErrorResult(nil, bifrostContext, prepared.secrets, true, http.StatusOK, headers, model, usageEvidence)
			}
			if chunk.BifrostError != nil {
				captureAppliedReasoning(&chunk.BifrostError.ExtraFields.RawRequest, &appliedReasoning)
				callCancel()
				result := streamErrorResult(chunk.BifrostError, bifrostContext, prepared.secrets, true, http.StatusOK, headers, model, usageEvidence)
				markBifrostRawResponseEvidenceStream(spec, &result, chunk.BifrostError)
				return result
			}
			if chunk.BifrostChatResponse == nil {
				callCancel()
				return streamErrorResult(nil, bifrostContext, prepared.secrets, true, http.StatusOK, headers, model, usageEvidence)
			}

			response := chunk.BifrostChatResponse
			captureAppliedReasoning(&response.ExtraFields.RawRequest, &appliedReasoning)
			if response.Model != "" {
				model = response.Model
			}
			payload, chunkUsage, err := encodeChatResponse(response)
			if err != nil {
				callCancel()
				return streamErrorResult(nil, bifrostContext, prepared.secrets, true, http.StatusOK, headers, model, usageEvidence)
			}
			if needsClientModelAlias(spec) {
				payload, err = rewriteClientResponseModel(spec.ClientProtocol, payload, spec.ClientModel)
				if err != nil {
					callCancel()
					return streamAliasFailure(http.StatusOK, headers, requestID, model, usageEvidence)
				}
			}
			preResponse.stop()
			sequence++
			if err := sink(execution.StreamEvent{
				Sequence: sequence,
				Kind:     execution.StreamEventData,
				Data:     frameSSE(payload),
			}); err != nil {
				callCancel()
				return streamSinkFailure(headers, requestID, model, usageEvidence)
			}
			if chunkUsage != nil {
				usageEvidence = cloneUsage(chunkUsage)
				sequence++
				if err := sink(execution.StreamEvent{
					Sequence: sequence,
					Kind:     execution.StreamEventUsage,
					Usage:    cloneUsage(chunkUsage),
				}); err != nil {
					callCancel()
					return streamSinkFailure(headers, requestID, model, usageEvidence)
				}
			}
			idleTimer.resume()
		}
	}
}
