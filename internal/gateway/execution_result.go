package gateway

import (
	"context"
	"fmt"
	"gpt-load/internal/execution"
	"gpt-load/internal/platform/contentcoding"
	"gpt-load/internal/protocol"
	"gpt-load/internal/usage"
	"io"
	"net/http"
)

func upstreamFromExecutionResult(
	ctx context.Context,
	input ForwardInput,
	result execution.AttemptResult,
) UpstreamResult {
	upstream := baseExecutionResult(input, result.DispatchState, result.ResponseStarted,
		result.StatusCode, result.Header, result.Model, result.UpstreamRequestID,
		result.Usage, result.Error)
	if result.AppliedReasoning != nil {
		upstream.AppliedReasoning = result.AppliedReasoning.Clone()
	}
	upstream.UpstreamProtocol = result.UpstreamProtocol
	if input.ClientProtocol == protocol.OpenAIImages ||
		embeddingsProtocol(input.ClientProtocol) {
		// AttemptResult owns Body after the executor returns. Buffered opaque
		// representations consume it synchronously, so move that ownership across
		// the internal boundary instead of cloning a large payload twice.
		upstream.Body = result.Body
		upstream.ClassificationBody = result.Body
	} else {
		upstream.Body = append([]byte(nil), result.Body...)
		upstream.ClassificationBody = append([]byte(nil), result.Body...)
	}
	if !result.ResponseStarted && result.Error != nil {
		upstream.Err = executionFailureError(ctx, result.Error)
	}
	if !isCompressedNativeUnary(input, result.Header) {
		observeUnaryChatFailure(input.ClientProtocol, &upstream)
	}
	return upstream
}

func isCompressedNativeUnary(input ForwardInput, headers http.Header) bool {
	if input.RouteMode != execution.RouteNative {
		return false
	}
	encoding, err := contentcoding.ParseContentEncoding(headerFieldValues(headers, "Content-Encoding"))
	return err == nil && encoding != contentcoding.Identity
}

func observeUnaryChatFailure(clientProtocol protocol.Protocol, upstream *UpstreamResult) {
	if upstream.ExecutionError == nil && blockedChatCompletion(
		clientProtocol, upstream.StatusCode, upstream.ClassificationBody) {
		upstream.ExecutionError = &execution.ErrorEvidence{
			Kind:       execution.ErrorKindProvider,
			OriginHint: execution.ErrorOriginUpstream,
			ScopeHint:  execution.ErrorScopeRequest,
			StatusCode: upstream.StatusCode,
			Code:       upstreamContentFilterCode,
			Summary:    upstreamContentFilterSummary,
		}
		upstream.ErrorSummary = upstreamContentFilterSummary
	}
	if upstream.ExecutionError == nil && emptyChatCompletion(
		clientProtocol, upstream.StatusCode, upstream.ClassificationBody, upstream.Usage) {
		upstream.EmptyCompletion = true
		upstream.ExecutionError = &execution.ErrorEvidence{
			Kind:       execution.ErrorKindProvider,
			OriginHint: execution.ErrorOriginUpstream,
			ScopeHint:  execution.ErrorScopeRequest,
			StatusCode: upstream.StatusCode,
			Code:       upstreamEmptyCompletionCode,
			Summary:    upstreamEmptyCompletionSummary,
		}
		upstream.ErrorSummary = upstreamEmptyCompletionSummary
	}
}

func upstreamFromExecutionStreamResult(
	ctx context.Context,
	input ForwardInput,
	result execution.StreamResult,
	streamUsage *execution.UsageEvidence,
) UpstreamResult {
	usageEvidence := result.Usage
	if usageEvidence == nil {
		usageEvidence = streamUsage
	}
	upstream := baseExecutionResult(input, result.DispatchState, result.ResponseStarted,
		result.StatusCode, result.Header, result.Model, result.UpstreamRequestID,
		usageEvidence, result.Error)
	if result.AppliedReasoning != nil {
		upstream.AppliedReasoning = result.AppliedReasoning.Clone()
	}
	upstream.UpstreamProtocol = result.UpstreamProtocol
	if !result.ResponseStarted && result.Error != nil {
		upstream.Err = executionFailureError(ctx, result.Error)
	}
	return upstream
}

func baseExecutionResult(
	input ForwardInput,
	dispatchState execution.DispatchState,
	responseStarted bool,
	statusCode int,
	header http.Header,
	model string,
	upstreamRequestID string,
	usageEvidence *execution.UsageEvidence,
	errorEvidence *execution.ErrorEvidence,
) UpstreamResult {
	result := UpstreamResult{
		StatusCode:            statusCode,
		Header:                cloneEndToEndHeaders(header),
		UpstreamReportedModel: model,
		ResponseModelObserved: model != "",
		RequestWritten:        dispatchState == execution.DispatchMaybeSent,
		DispatchState:         dispatchState,
		ResponseStarted:       responseStarted,
		UpstreamRequestID:     upstreamRequestID,
	}
	if usageEvidence != nil {
		result.Usage = usageEvidence.Normalized
	} else if input.ObserveUsage {
		result.Usage = usage.Result{State: usage.StateMissing}
	} else {
		result.Usage = usage.Result{State: usage.StateNotApplicable}
	}
	if errorEvidence != nil {
		copy := errorEvidence.Clone()
		result.ExecutionError = &copy
		result.ErrorSummary = copy.Summary
		result.ProviderErrorBeforeCommit = responseStarted &&
			statusCode >= http.StatusOK && statusCode < http.StatusMultipleChoices
	}
	return result
}

func executionFailureError(ctx context.Context, evidence *execution.ErrorEvidence) error {
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	if evidence == nil {
		return fmt.Errorf("upstream execution failed")
	}
	switch evidence.Kind {
	case execution.ErrorKindCanceled:
		return context.Canceled
	case execution.ErrorKindTimeout:
		return upstreamExecutionTimeoutError{}
	case execution.ErrorKindInvalidRequest, execution.ErrorKindProvider, execution.ErrorKindInternal:
		return fmt.Errorf("%w: upstream execution failed", ErrUpstreamProtocol)
	default:
		return fmt.Errorf("upstream execution failed")
	}
}

type upstreamExecutionTimeoutError struct{}

func (upstreamExecutionTimeoutError) Error() string   { return "upstream execution timed out" }
func (upstreamExecutionTimeoutError) Timeout() bool   { return true }
func (upstreamExecutionTimeoutError) Temporary() bool { return true }

func executionInputFailure(cause error) UpstreamResult {
	if cause == nil {
		cause = fmt.Errorf("execution runtime is unavailable")
	}
	evidence := execution.ErrorEvidence{
		Kind:    execution.ErrorKindInvalidRequest,
		Summary: "invalid execution attempt",
	}
	return UpstreamResult{
		Err:            fmt.Errorf("%w: %v", ErrUpstreamProtocol, cause),
		DispatchState:  execution.DispatchNotSent,
		ExecutionError: &evidence,
		ErrorSummary:   evidence.Summary,
	}
}

func appendExecutionErrorBody(current, chunk []byte) []byte {
	remaining := maxStreamingErrorBodyBytes - len(current)
	if remaining <= 0 {
		return current
	}
	if len(chunk) > remaining {
		chunk = chunk[:remaining]
	}
	return append(current, chunk...)
}

func executionStreamProtocolFailure(cause error) error {
	if cause == nil {
		cause = fmt.Errorf("invalid upstream SSE stream")
	}
	return &streamFailure{
		kind: streamFailureProtocol,
		err:  fmt.Errorf("%w: %v", ErrUpstreamProtocol, cause),
	}
}

// responsesSSEFramingEnabled reports whether this attempt forwards the buffered
// OpenAI Responses wire. Every other dialect and the live path keep their exact
// previous behavior; only this case applies the Responses framing normalizer.
func responsesSSEFramingEnabled(input ForwardInput) bool {
	return input.BufferedStream && input.ClientProtocol == protocol.OpenAIResponses
}

// writeResponsesFramingRemainder flushes the normalizer's final bytes through
// the same commit/write/flush path as the streaming sink. Framing output that
// arrives before any response metadata is a protocol failure.
func writeResponsesFramingRemainder(
	controller *streamWriteController,
	ready *execution.StreamEvent,
	remaining []byte,
	committed bool,
	onStreamReady func(),
) (bool, error) {
	if len(remaining) == 0 {
		return committed, nil
	}
	if !committed {
		if ready == nil {
			return false, &streamFailure{
				kind: streamFailureProtocol,
				err:  fmt.Errorf("%w: framing output arrived before response metadata", ErrUpstreamProtocol),
			}
		}
		if err := commitStream(controller, ready.StatusCode, ready.Header, remaining); err != nil {
			return false, err
		}
		if onStreamReady != nil {
			onStreamReady()
		}
		return true, nil
	}
	written, err := controller.write(remaining)
	if err != nil {
		return committed, &streamFailure{
			kind: streamFailureDownstreamWrite,
			err:  fmt.Errorf("write execution stream: %w", err),
		}
	}
	if written != len(remaining) {
		return committed, &streamFailure{
			kind: streamFailureDownstreamWrite,
			err:  fmt.Errorf("write execution stream: %w", io.ErrShortWrite),
		}
	}
	if err := controller.flush(); err != nil {
		return committed, &streamFailure{
			kind: streamFailureDownstreamWrite,
			err:  fmt.Errorf("flush execution stream: %w", err),
		}
	}
	return committed, nil
}

func preferCapturedStreamUsage(
	current usage.Result,
	captured usage.Result,
) usage.Result {
	switch captured.State {
	case usage.StateComplete:
		if current.State != usage.StateComplete {
			return captured
		}
	case usage.StatePartial:
		if current.State == usage.StateMissing || current.State == "" {
			return captured
		}
	case usage.StateMissing:
		if current.State == "" {
			return captured
		}
	}
	return current
}

func executionStreamObservation(
	ctx context.Context,
	terminal execution.StreamResult,
	downstreamErr error,
	streamEvents *streamEventObserver,
) StreamObservation {
	if downstreamErr != nil {
		return observeStreamTermination(ctx, downstreamErr, streamEvents)
	}
	if terminal.Error == nil {
		return streamEvents.endObservation()
	}
	switch terminal.Error.Kind {
	case execution.ErrorKindCanceled:
		return observeStreamTermination(ctx, context.Canceled, streamEvents)
	case execution.ErrorKindTimeout:
		return streamTerminalObservationWithResponseID(StreamEndIdleTimeout, streamEvents.responseID)
	case execution.ErrorKindProvider, execution.ErrorKindHTTP:
		observation := streamEvents.endObservation()
		if observation.EndReason == StreamEndSSEError {
			return observation
		}
		return StreamObservation{
			EndReason:    StreamEndSSEError,
			ErrorSummary: terminal.Error.Summary,
			ResponseID:   streamEvents.responseID,
		}
	case execution.ErrorKindInvalidRequest, execution.ErrorKindInternal:
		return streamTerminalObservationWithResponseID(StreamEndUpstreamProtocolError, streamEvents.responseID)
	default:
		return streamTerminalObservationWithResponseID(StreamEndUpstreamTerminated, streamEvents.responseID)
	}
}

var _ AttemptForwarder = (*ExecutionForwarder)(nil)
