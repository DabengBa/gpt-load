package bifrost

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
)

const interactionsPathContext = "/v1beta/interactions"

func isInteractionsModelTrace(spec execution.AttemptSpec) bool {
	return spec.ChannelID == string(channel.GeminiInteractions) && spec.Operation == execution.OperationModelTrace
}

func isResponsesLifecycle(operation execution.Operation) bool {
	switch operation {
	case execution.OperationResponsesRetrieve, execution.OperationResponsesCancel, execution.OperationResponsesDelete:
		return true
	}
	return false
}

func (r *Runtime) executeConvertedResponsesLifecycle(
	parent context.Context,
	spec execution.AttemptSpec,
	prepared preparedAttempt,
) execution.AttemptResult {
	requestContext, requestCancel := boundedRequestContext(parent, spec.Timeouts.Request)
	defer requestCancel()
	callContext, callCancel := context.WithCancel(requestContext)
	defer callCancel()
	bifrostContext := r.newSDKContext(callContext, spec, prepared.directKey)
	enableConvertedWireCapture(bifrostContext, prepared)
	setTypedRequestURL(bifrostContext, prepared.typedURL)

	var body []byte
	var headers http.Header
	var model string
	var usage *execution.UsageEvidence
	switch {
	case prepared.responsesRetrieve != nil:
		response, bifrostError := r.core.ResponsesRetrieveRequest(bifrostContext, prepared.responsesRetrieve)
		if bifrostError != nil {
			return convertedUnaryErrorResult(bifrostError, bifrostContext, prepared.secrets)
		}
		if response == nil {
			return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned no response")
		}
		var encodeErr error
		body, usage, encodeErr = encodeConvertedResponsesResponse(prepared.clientProtocol, bifrostContext, response)
		if encodeErr != nil {
			return startedUnaryFailure(http.StatusOK, nil, execution.ErrorKindInternal, "encode converted response")
		}
		headers = responseHeaders(response.ExtraFields.ProviderResponseHeaders, bifrostContext, false)
		model = response.Model
	case prepared.responsesDelete != nil:
		response, bifrostError := r.core.ResponsesDeleteRequest(bifrostContext, prepared.responsesDelete)
		if bifrostError != nil {
			return convertedUnaryErrorResult(bifrostError, bifrostContext, prepared.secrets)
		}
		if response == nil {
			return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned no response")
		}
		var encodeErr error
		body, encodeErr = json.Marshal(response)
		if encodeErr != nil {
			return startedUnaryFailure(http.StatusOK, nil, execution.ErrorKindInternal, "encode converted response")
		}
		headers = responseHeaders(nil, bifrostContext, false)
	case prepared.responsesCancel != nil:
		response, bifrostError := r.core.ResponsesCancelRequest(bifrostContext, prepared.responsesCancel)
		if bifrostError != nil {
			return convertedUnaryErrorResult(bifrostError, bifrostContext, prepared.secrets)
		}
		if response == nil {
			return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned no response")
		}
		var encodeErr error
		body, usage, encodeErr = encodeConvertedResponsesResponse(prepared.clientProtocol, bifrostContext, response)
		if encodeErr != nil {
			return startedUnaryFailure(http.StatusOK, nil, execution.ErrorKindInternal, "encode converted response")
		}
		headers = responseHeaders(response.ExtraFields.ProviderResponseHeaders, bifrostContext, false)
		model = response.Model
	default:
		return attemptedUnaryFailure(execution.ErrorKindInternal, "unsupported converted lifecycle")
	}
	return execution.AttemptResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        http.StatusOK,
		Header:            headers,
		Body:              body,
		Model:             model,
		UpstreamRequestID: upstreamRequestID(headers),
		Usage:             usage,
	}
}

func buildConvertedResponsesLifecycle(spec execution.AttemptSpec, provider schemas.ModelProvider) preparedAttempt {
	switch spec.Operation {
	case execution.OperationResponsesRetrieve:
		request := &schemas.BifrostResponsesRetrieveRequest{Provider: provider, ResponseID: responseIDFromPath(spec.Path), RawRequestBody: spec.Body}
		request.Stream = schemas.Ptr(false)
		return preparedAttempt{responsesRetrieve: request}
	case execution.OperationResponsesDelete:
		return preparedAttempt{responsesDelete: &schemas.BifrostResponsesDeleteRequest{Provider: provider, ResponseID: responseIDFromPath(spec.Path), RawRequestBody: spec.Body}}
	case execution.OperationResponsesCancel:
		return preparedAttempt{responsesCancel: &schemas.BifrostResponsesCancelRequest{Provider: provider, ResponseID: responseIDFromPath(spec.Path), RawRequestBody: spec.Body}}
	}
	return preparedAttempt{}
}

func responseIDFromPath(path string) string {
	remainder, ok := strings.CutPrefix(path, "/v1/responses/")
	if !ok {
		return ""
	}
	id := strings.TrimSuffix(remainder, "/cancel")
	if index := strings.IndexByte(id, '/'); index >= 0 {
		id = id[:index]
	}
	return id
}
