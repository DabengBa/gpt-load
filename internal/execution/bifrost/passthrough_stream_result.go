package bifrost

import (
	"bytes"
	"context"
	"net/http"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func usageEvidenceFromPassthroughForSpec(
	spec execution.AttemptSpec,
	source *schemas.BifrostPassthroughUsage,
) (*execution.UsageEvidence, error) {
	if spec.ClientProtocol == protocol.OpenAIImages || spec.ClientProtocol == protocol.Rerank {
		return nil, nil
	}
	return usageEvidenceFromPassthrough(source)
}

func nativeStreamRuntimeFailure(
	bifrostContext *schemas.BifrostContext,
	secrets []string,
	started bool,
	status int,
	headers http.Header,
	model string,
	usageEvidence *execution.UsageEvidence,
) execution.StreamResult {
	return streamErrorResult(nil, bifrostContext, secrets, started, status, headers, model, usageEvidence)
}

func nativeStreamContextFailure(
	ctx context.Context,
	preResponseExpired bool,
	started bool,
	status int,
	headers http.Header,
	requestID string,
	model string,
	usageEvidence *execution.UsageEvidence,
) execution.StreamResult {
	if !started {
		return streamContextFailure(ctx, preResponseExpired, false, nil, "", model, usageEvidence)
	}
	kind, summary := contextFailure(ctx, preResponseExpired)
	return execution.StreamResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        status,
		Header:            headers.Clone(),
		Model:             model,
		UpstreamRequestID: requestID,
		Usage:             cloneUsage(usageEvidence),
		Error: &execution.ErrorEvidence{
			Kind:      kind,
			Summary:   summary,
			RequestID: requestID,
		},
	}
}

func nativeStreamSinkFailure(
	status int,
	headers http.Header,
	requestID string,
	model string,
	usageEvidence *execution.UsageEvidence,
) execution.StreamResult {
	return execution.StreamResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        status,
		Header:            headers.Clone(),
		Model:             model,
		UpstreamRequestID: requestID,
		Usage:             cloneUsage(usageEvidence),
		Error: &execution.ErrorEvidence{
			Kind:      execution.ErrorKindCanceled,
			Summary:   "stream consumer stopped",
			RequestID: requestID,
		},
	}
}

func streamAliasFailure(
	status int,
	headers http.Header,
	requestID string,
	model string,
	usageEvidence *execution.UsageEvidence,
) execution.StreamResult {
	return execution.StreamResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        status,
		Header:            headers.Clone(),
		Model:             model,
		UpstreamRequestID: requestID,
		Usage:             cloneUsage(usageEvidence),
		Error: &execution.ErrorEvidence{
			Kind:      execution.ErrorKindInternal,
			Summary:   "rewrite client response model",
			RequestID: requestID,
		},
	}
}

func nativeStreamProtocolFailure(
	status int,
	headers http.Header,
	requestID string,
	model string,
	usageEvidence *execution.UsageEvidence,
) execution.StreamResult {
	return execution.StreamResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        status,
		Header:            headers.Clone(),
		Model:             model,
		UpstreamRequestID: requestID,
		Usage:             cloneUsage(usageEvidence),
		Error: &execution.ErrorEvidence{
			Kind:      execution.ErrorKindInternal,
			Summary:   "invalid upstream SSE stream",
			RequestID: requestID,
		},
	}
}

func finishNativeStream(
	status int,
	headers http.Header,
	requestID string,
	model string,
	usageEvidence *execution.UsageEvidence,
	errorBody []byte,
	secrets []string,
) execution.StreamResult {
	result := execution.StreamResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        status,
		Header:            headers.Clone(),
		Model:             model,
		UpstreamRequestID: requestID,
		Usage:             cloneUsage(usageEvidence),
	}
	if status < http.StatusOK || status >= http.StatusMultipleChoices {
		result.Error = passthroughHTTPError(status, headers, errorBody, secrets)
	}
	return result
}

func appendBounded(destination *bytes.Buffer, source []byte, limit int) {
	if destination == nil || limit <= 0 || destination.Len() >= limit {
		return
	}
	remaining := limit - destination.Len()
	if len(source) > remaining {
		source = source[:remaining]
	}
	_, _ = destination.Write(source)
}

func validUpstreamStatus(status int) bool { return status >= 100 && status <= 599 }
