package bifrost

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/maximhq/bifrost/core/providers/anthropic"
	"github.com/maximhq/bifrost/core/providers/gemini"
	"github.com/maximhq/bifrost/core/providers/openai"
	providerutils "github.com/maximhq/bifrost/core/providers/utils"
	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/execution/geminiembedding"
	"gpt-load/internal/execution/geminiimage"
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
	var rawProbePassthrough bool
	var prepared preparedAttempt
	defer func() {
		normalizeImagesAttemptResult(spec, &result)
		normalizeEmbeddingsAttemptResult(spec, &result)
		normalizeRerankAttemptResult(spec, &result)
		normalizeProbeAttemptResult(spec, &result, rawProbePassthrough)
		normalizeDiagnosticAttemptResult(spec, &result, rawProbePassthrough)
		markProbeRouteEvidence(spec, prepared, &result)
		if r.providerKind(spec) == channel.ProviderMultiProtocolGateway {
			normalizeGatewayProtocolProbeResult(spec, &result)
		}
	}()
	var preflightError *execution.AttemptResult
	prepared, preflightError = r.prepare(spec, false)
	if preflightError != nil {
		return *preflightError
	}
	rawProbePassthrough = (spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace) && prepared.passthrough != nil
	var appliedReasoning *reasoning.Config
	defer func() {
		if result.AppliedReasoning == nil {
			result.AppliedReasoning = appliedReasoning
		}
		result.UpstreamProtocol = prepared.upstreamProtocol
		if result.Error != nil && execution.UpstreamCountTokensUnsupported(
			spec.Operation,
			result.Error.StatusCode,
			result.Error.Type,
			result.Error.Code,
		) {
			result.Error.Hint = execution.FailureHintRequestRejected
		}
	}()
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
		captureAppliedReasoning(&outcome.err.ExtraFields.RawRequest, &appliedReasoning)
		var result execution.AttemptResult
		if prepared.mode == channel.RouteConverted {
			result = convertedUnaryErrorResult(outcome.err, bifrostContext, prepared.secrets)
		} else {
			result = unaryErrorResult(outcome.err, bifrostContext, prepared.secrets)
		}
		markBifrostRawResponseEvidence(spec, &result, outcome.err)
		return result
	}
	if outcome.response != nil {
		captureAppliedReasoning(&outcome.response.ExtraFields.RawRequest, &appliedReasoning)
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
			if extraction := probeAnswerPresent(spec.ClientProtocol, rawBody, rawProbePassthrough); !extraction.valid {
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

	requestContext, requestCancel := boundedRequestContext(parent, spec.Timeouts.Request)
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
	preResponse.stop()
	if outcome.err != nil {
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
		case <-requestContext.Done():
			callCancel()
			return streamContextFailure(requestContext, false, true, headers, requestID, model, usageEvidence)
		case <-idleTimer.channel():
			callCancel()
			return streamContextFailure(requestContext, true, true, headers, requestID, model, usageEvidence)
		case chunk, open := <-outcome.stream:
			idleTimer.pause()
			if requestContext.Err() != nil {
				callCancel()
				return streamContextFailure(requestContext, false, true, headers, requestID, model, usageEvidence)
			}
			if !open {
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

func (r *Runtime) prepare(spec execution.AttemptSpec, stream bool) (preparedAttempt, *execution.AttemptResult) {
	if r == nil || r.core == nil || r.registry == nil {
		failure := notSentUnaryFailure(execution.ErrorKindInternal, "execution runtime is unavailable")
		return preparedAttempt{}, &failure
	}
	if r.closed.Load() {
		failure := notSentUnaryFailure(execution.ErrorKindInternal, "execution runtime is shut down")
		return preparedAttempt{}, &failure
	}
	if err := spec.Validate(); err != nil {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid execution attempt: "+safeValidationReason(err))
		return preparedAttempt{}, &failure
	}
	if (spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace) && !spec.ClientProtocol.SupportsGeneratedText() &&
		spec.ClientProtocol != protocol.GeminiEmbeddings && spec.ClientProtocol != protocol.OpenAIEmbeddings && spec.ClientProtocol != protocol.Rerank {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "probe protocol does not support generated text")
		return preparedAttempt{}, &failure
	}
	if !supportedRequestShape(spec, stream) {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "unsupported protocol or operation")
		return preparedAttempt{}, &failure
	}

	channelID := channel.ID(spec.ChannelID)
	if len(bytes.TrimSpace(spec.TargetConfig)) == 0 {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "channel target is required")
		return preparedAttempt{}, &failure
	}
	resolved, err := r.registry.ResolveExecutionTarget(channelID, spec.TargetConfig)
	if err != nil {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid channel target: "+safeValidationReason(err))
		return preparedAttempt{}, &failure
	}
	if spec.Operation == execution.OperationModelTrace {
		// A fingerprint challenge always runs on the channel's declared generative
		// route, resolved by model. A multi-protocol gateway still resolves per
		// protocol, so it shares the probe route lookup below.
		var challengeOK bool
		if resolved.ProviderKind == channel.ProviderMultiProtocolGateway {
			mode, ok := resolved.ModeForModel(
				spec.ClientProtocol, execution.OperationModelTrace, spec.UpstreamModel,
			)
			challengeOK = ok && channel.RouteMode(mode) == channel.RouteMode(spec.RouteMode)
		} else {
			challengeProtocol, challengeMode, ok := resolved.ModelTraceRoute(spec.UpstreamModel)
			challengeOK = ok && challengeProtocol == spec.ClientProtocol &&
				channel.RouteMode(challengeMode) == channel.RouteMode(spec.RouteMode)
		}
		if !challengeOK {
			failure := notSentConversionFailure(
				execution.ErrorCodeTargetConversionNotSupported,
				"channel fingerprint route does not match the requested protocol or route",
			)
			return preparedAttempt{}, &failure
		}
	}
	if spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace {
		var probeOK bool
		if providerKind := resolved.ProviderKind; providerKind == channel.ProviderMultiProtocolGateway || !spec.ClientProtocol.SupportsGeneratedText() {
			var probeMode channel.RouteMode
			probeMode, probeOK = resolved.ModeForModel(
				spec.ClientProtocol, execution.OperationProbe, spec.UpstreamModel,
			)
			if probeOK && channel.RouteMode(probeMode) != channel.RouteMode(spec.RouteMode) {
				probeOK = false
			}
		} else {
			probeProtocol, probeMode, contractOK := resolved.ProbeRoute(spec.UpstreamModel)
			probeOK = contractOK && probeProtocol.SupportsGeneratedText() &&
				probeProtocol == spec.ClientProtocol && channel.RouteMode(probeMode) == channel.RouteMode(spec.RouteMode)
		}
		if !probeOK {
			failure := notSentConversionFailure(
				execution.ErrorCodeTargetConversionNotSupported,
				"channel probe contract does not match the requested protocol or route",
			)
			return preparedAttempt{}, &failure
		}
	}
	providerKind := resolved.ProviderKind
	if r.fixedConfig == nil {
		failure := notSentUnaryFailure(execution.ErrorKindInternal, "provider runtime config is unavailable")
		return preparedAttempt{}, &failure
	}
	effective, effectiveErr := buildEffectiveProviderConfigForAttempt(resolved, spec, r.allowPrivate)
	fixedFingerprint := r.fixedConfig.fingerprint
	fixedCanonical := r.fixedConfig.canonical
	if r.fixedConfig.baseFingerprint != "" {
		fixedFingerprint = r.fixedConfig.baseFingerprint
		fixedCanonical = r.fixedConfig.baseCanonical
	}
	if effectiveErr != nil || effective.fingerprint != fixedFingerprint ||
		!bytes.Equal(effective.canonical, fixedCanonical) {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "execution target does not match provider runtime")
		return preparedAttempt{}, &failure
	}
	mode := channel.RouteMode(spec.RouteMode)
	declaredMode, ok := resolved.ModeForModel(spec.ClientProtocol, spec.Operation, spec.UpstreamModel)
	if !ok || declaredMode != mode {
		failure := notSentConversionFailure(
			execution.ErrorCodeTargetConversionNotSupported,
			"channel does not support the requested route",
		)
		return preparedAttempt{}, &failure
	}
	if !spec.RouteRequirement.Allows(execution.RouteMode(mode)) {
		failure := notSentConversionFailure(
			execution.ErrorCodeCriticalSemanticLoss,
			"converted route cannot preserve provider resource semantics",
		)
		return preparedAttempt{}, &failure
	}
	// The outer attempt stays a probe for result classification and route
	// validation. Typed Responses providers use the normal request builder so
	// configured additions and removals survive SDK conversion.
	if spec.Operation == execution.OperationProbe && spec.ClientProtocol == protocol.OpenAIResponses &&
		len(spec.ProbePreparedBody) > 0 && providerKind != channel.ProviderOpenAI && providerKind != channel.ProviderMultiProtocolGateway {
		spec.Operation = execution.OperationResponsesCreate
		spec.Method, spec.Path = http.MethodPost, "/v1/responses"
		spec.Body, spec.ProbePreparedBody = spec.ProbePreparedBody, nil
	}
	if spec.Operation == execution.OperationProbe && spec.ClientProtocol == protocol.OpenAICompletions && len(spec.ProbePreparedBody) > 0 {
		spec.Operation = execution.OperationChatCompletion
		spec.Method, spec.Path = http.MethodPost, "/v1/chat/completions"
		spec.Body, spec.ProbePreparedBody = spec.ProbePreparedBody, nil
		if spec.RouteMode == execution.RouteNative && spec.Header.Get("Content-Type") == "" {
			spec.Header = spec.Header.Clone()
			if spec.Header == nil {
				spec.Header = make(http.Header)
			}
			spec.Header.Set("Content-Type", "application/json")
		}
	}
	if spec.Operation == execution.OperationProbe && spec.ClientProtocol == protocol.Anthropic && len(spec.ProbePreparedBody) > 0 {
		spec.Operation = execution.OperationChatCompletion
		spec.Method, spec.Path = http.MethodPost, "/v1/messages"
		spec.Body, spec.ProbePreparedBody = spec.ProbePreparedBody, nil
		if spec.RouteMode == execution.RouteNative && spec.Header.Get("Content-Type") == "" {
			spec.Header = spec.Header.Clone()
			if spec.Header == nil {
				spec.Header = make(http.Header)
			}
			spec.Header.Set("Content-Type", "application/json")
		}
	}
	if spec.Operation == execution.OperationProbe && spec.ClientProtocol == protocol.Gemini && len(spec.ProbePreparedBody) > 0 {
		spec.Operation = execution.OperationChatCompletion
		spec.Method, spec.Path = http.MethodPost, "/v1beta/models/"+url.PathEscape(spec.UpstreamModel)+":generateContent"
		spec.Body, spec.ProbePreparedBody = spec.ProbePreparedBody, nil
	}
	if spec.Operation == execution.OperationProbe && len(spec.ProbePreparedBody) > 0 &&
		(spec.ClientProtocol == protocol.GeminiEmbeddings || spec.ClientProtocol == protocol.OpenAIEmbeddings) {
		spec.Operation = execution.OperationEmbeddingsCreate
		spec.Method, spec.Path = http.MethodPost, "/v1/embeddings"
		if spec.ClientProtocol == protocol.GeminiEmbeddings {
			spec.Path = "/v1beta/models/" + url.PathEscape(spec.UpstreamModel) + ":embedContent"
		}
		spec.Body, spec.ProbePreparedBody = spec.ProbePreparedBody, nil
	}
	if spec.Operation == execution.OperationResponsesCreate &&
		spec.RouteRequirement.Normalize() == execution.RouteRequirementNative {
		var stateSupported bool
		if spec.ResponsesStorePreference == execution.ResponsesStorePreferenceRequireStored {
			stateSupported = resolved.ResponsesStoreHandling(spec.ClientProtocol, spec.Operation) == channel.ResponsesStoreHandlingUpstreamManaged
		} else {
			stateSupported = resolved.SupportsResponsesLifecycle()
		}
		if !stateSupported {
			failure := notSentConversionFailure(
				execution.ErrorCodeCriticalSemanticLoss,
				"target does not support required Responses state",
			)
			return preparedAttempt{}, &failure
		}
	}
	if spec.Operation == execution.OperationResponsesPassthrough &&
		providerKind != channel.ProviderOpenAI &&
		providerKind != channel.ProviderOpenAICompatible &&
		providerKind != channel.ProviderMultiProtocolGateway {
		failure := notSentConversionFailure(
			execution.ErrorCodeTargetConversionNotSupported,
			"Responses passthrough requires an OpenAI provider",
		)
		return preparedAttempt{}, &failure
	}
	provider := r.fixedConfig.provider
	customTargetBaseURL := ""
	if r.fixedConfig.custom {
		customTargetBaseURL = r.fixedConfig.targetBaseURL
	}
	if mode == channel.RouteNative && spec.Operation == execution.OperationListModels &&
		!providerKindNativeForClient(providerKind, spec.ClientProtocol) {
		failure := notSentConversionFailure(
			execution.ErrorCodeTargetConversionNotSupported,
			"native route does not match the client protocol",
		)
		return preparedAttempt{}, &failure
	}
	safeQuery := safeAttemptQuery(spec)
	if mode == channel.RouteConverted {
		// 源协议的调用标记和响应格式不能继承到其他协议的目标 URL。
		switch spec.ClientProtocol {
		case protocol.Anthropic:
			safeQuery = removeRawQueryValue(safeQuery, "beta")
		case protocol.Gemini:
			safeQuery = removeRawQueryValue(safeQuery, "alt")
			safeQuery = removeRawQueryValue(safeQuery, "$alt")
		}
	}
	convertedImages := mode == channel.RouteConverted && spec.ClientProtocol == protocol.OpenAIImages && providerKind == channel.ProviderGemini
	convertedEmbeddings := mode == channel.RouteConverted && spec.ClientProtocol == protocol.OpenAIEmbeddings && providerKind == channel.ProviderGemini
	nativeGeminiFamily := spec.ClientProtocol == protocol.Gemini || spec.ClientProtocol == protocol.GeminiEmbeddings
	if convertedImages || convertedEmbeddings || mode == channel.RouteNative && nativeGeminiFamily &&
		(providerKind == channel.ProviderGemini || providerKind == channel.ProviderGoogleVertex ||
			providerKind == channel.ProviderMultiProtocolGateway) {
		safeQuery = removeRawQueryValue(safeQuery, "alt")
		if stream {
			safeQuery = setRawQueryValue(safeQuery, "alt", "sse")
		}
	}

	credential, err := r.registry.ValidateCredential(channelID, spec.Credential.Data())
	if err != nil {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid credential: "+safeValidationReason(err))
		return preparedAttempt{}, &failure
	}
	directKey, secrets, err := directKeyForAttempt(spec, providerKind, spec.TargetConfig, credential)
	if err != nil {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid credential")
		return preparedAttempt{}, &failure
	}
	if providerKind == channel.ProviderDeepSeek && spec.ClientProtocol == protocol.Anthropic {
		directKey.UseAnthropicEndpoints = schemas.Ptr(true)
	}
	if spec.ClientProtocol == protocol.Rerank {
		return prepareRerank(spec, resolved, provider, directKey, secrets)
	}
	if spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace {
		if spec.ClientProtocol == protocol.GeminiEmbeddings && providerKind == channel.ProviderGemini {
			return preparedAttempt{provider: provider, mode: mode, upstreamProtocol: protocol.GeminiEmbeddings,
				directKey: directKey, secrets: secrets,
				passthrough: &schemas.BifrostPassthroughRequest{Provider: provider, Model: spec.UpstreamModel,
					Method: http.MethodPost, Path: "/models/" + url.PathEscape(spec.UpstreamModel) + ":embedContent",
					Body: []byte(geminiEmbeddingsProbeBody), SafeHeaders: map[string]string{"Content-Type": "application/json"}}}, nil
		}
		if mode == channel.RouteNative && providerKind == channel.ProviderGoogleVertex {
			passthroughPath, pathErr := vertexNativeGeminiPath(spec.UpstreamModel, "generateContent")
			if pathErr != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid channel probe target")
				return preparedAttempt{}, &failure
			}
			probeBody, marshalErr := marshalNativeProbeBody(spec, protocol.Gemini, spec.UpstreamModel, probeOutputTokenBudget(spec))
			if marshalErr != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInternal, "encode native probe body")
				return preparedAttempt{}, &failure
			}
			return preparedAttempt{
				provider:         provider,
				mode:             mode,
				upstreamProtocol: protocol.Gemini,
				passthrough: &schemas.BifrostPassthroughRequest{
					Provider: provider,
					Model:    spec.UpstreamModel,
					Method:   http.MethodPost,
					Path:     passthroughPath,
					Body:     probeBody,
					SafeHeaders: map[string]string{
						"Content-Type": "application/json",
					},
				},
				directKey: directKey,
				secrets:   secrets,
			}, nil
		}
		if providerKind == channel.ProviderMultiProtocolGateway && spec.ClientProtocol != protocol.OpenAICompletions {
			return prepareGatewayProtocolProbe(spec, resolved, provider, directKey, secrets)
		}
		if mode == channel.RouteNative &&
			(providerKind == channel.ProviderAnthropic || providerKind == channel.ProviderGemini) {
			probeBody, marshalErr := marshalNativeProbeBody(spec, spec.ClientProtocol, spec.UpstreamModel, probeOutputTokenBudget(spec))
			if marshalErr != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInternal, "encode native probe body")
				return preparedAttempt{}, &failure
			}
			probePath := "/v1/messages"
			if providerKind == channel.ProviderGemini {
				probePath = "/models/" + url.PathEscape(spec.UpstreamModel) + ":generateContent"
			}
			return preparedAttempt{
				provider: provider, mode: mode, upstreamProtocol: spec.ClientProtocol,
				passthrough: &schemas.BifrostPassthroughRequest{
					Provider: provider, Model: spec.UpstreamModel, Method: http.MethodPost,
					Path: probePath, Body: probeBody,
					SafeHeaders: map[string]string{"Content-Type": "application/json"},
				},
				directKey: directKey, secrets: secrets,
			}, nil
		}
		if mode == channel.RouteNative && providerKind == channel.ProviderOpenAI &&
			spec.ClientProtocol == protocol.OpenAIResponses {
			probeBody, marshalErr := json.Marshal(responsesProbePayload(spec))
			if len(spec.ProbePreparedBody) > 0 {
				probeBody, marshalErr = sanitizePreparedResponsesProbe(spec)
			}
			if marshalErr == nil {
				probeBody, marshalErr = applyModelTraceEffort(spec, protocol.OpenAIResponses, probeBody)
			}
			if marshalErr != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInternal, "encode native Responses probe body")
				return preparedAttempt{}, &failure
			}
			return preparedAttempt{
				provider: provider, mode: mode, upstreamProtocol: protocol.OpenAIResponses,
				clientProtocol: protocol.OpenAIResponses, directKey: directKey, secrets: secrets,
				passthrough: &schemas.BifrostPassthroughRequest{
					Provider: provider, Model: spec.UpstreamModel, Method: http.MethodPost,
					Path: "/v1/responses", Body: probeBody,
					SafeHeaders: map[string]string{"Content-Type": "application/json"},
				},
			}, nil
		}
		responses := spec.ClientProtocol == protocol.OpenAIResponses ||
			(mode == channel.RouteConverted &&
				(spec.ClientProtocol == protocol.Anthropic || spec.ClientProtocol == protocol.Gemini))
		request := newProbeRequest(spec, provider, providerKind, spec.UpstreamModel, probeOutputTokenBudget(spec))
		if providerKind == channel.ProviderMultiProtocolGateway {
			baseURL, configured, targetErr := targetBaseURL(resolved.TargetConfig)
			if targetErr != nil || !configured {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid multi-protocol gateway probe target")
				return preparedAttempt{}, &failure
			}
			typedURL, targetErr := resolveMultiProtocolGatewayTargetURL(baseURL, "/v1/chat/completions", "")
			if targetErr != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid multi-protocol gateway probe target")
				return preparedAttempt{}, &failure
			}
			return preparedAttempt{
				provider: provider, mode: mode, upstreamProtocol: protocol.OpenAICompletions,
				request: request, typedURL: typedURL, clientProtocol: spec.ClientProtocol,
				directKey: directKey, secrets: secrets,
			}, nil
		}
		typedURL, upstreamProtocol, targetErr := convertedTypedTarget(
			providerKind,
			customTargetBaseURL,
			spec.UpstreamModel,
			responses,
			false,
			"",
		)
		if targetErr == nil && mode == channel.RouteNative && providerKind == channel.ProviderDeepSeek {
			typedURL, upstreamProtocol, targetErr = deepSeekNativeTypedTarget(customTargetBaseURL, spec.ClientProtocol, "")
		}
		if targetErr != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid channel probe target")
			return preparedAttempt{}, &failure
		}
		prepared := preparedAttempt{
			provider: provider, mode: mode, upstreamProtocol: upstreamProtocol, typedURL: typedURL,
			clientProtocol: spec.ClientProtocol, directKey: directKey, secrets: secrets,
		}
		if responses {
			prepared.responsesRequest = request.ToResponsesRequest()
		} else {
			prepared.request = request
		}
		return prepared, nil
	}
	if spec.Operation == execution.OperationEmbeddingsCreate && spec.ClientProtocol == protocol.OpenAIEmbeddings && !convertedEmbeddings {
		request, conversionErr := buildEmbeddingRequest(spec, provider)
		if conversionErr != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid Embeddings request body")
			failure.Error.OriginHint = execution.ErrorOriginClient
			failure.Error.ScopeHint = execution.ErrorScopeRequest
			failure.Error.ReplaySafety = execution.ReplaySafetyUnknown
			return preparedAttempt{}, &failure
		}
		typedURL, targetErr := embeddingTypedTarget(providerKind, resolved.TargetConfig, safeQuery)
		if targetErr != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid Embeddings target")
			return preparedAttempt{}, &failure
		}
		return preparedAttempt{
			provider: provider, mode: mode, upstreamProtocol: protocol.OpenAIEmbeddings,
			embeddingRequest: request, typedURL: typedURL,
			clientProtocol: spec.ClientProtocol, directKey: directKey, secrets: secrets,
		}, nil
	}
	_, nativeMessagePassthrough := nativeMessageProvider(providerKind, spec)
	if nativeMessagePassthrough && providerKind == channel.ProviderDeepSeek && spec.ClientProtocol == protocol.Anthropic {
		var input struct {
			Container json.RawMessage `json:"container"`
		}
		if err := json.Unmarshal(spec.Body, &input); err != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid Anthropic request body")
			return preparedAttempt{}, &failure
		}
		if len(input.Container) > 0 && !bytes.Equal(bytes.TrimSpace(input.Container), []byte("null")) {
			failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, "DeepSeek Anthropic route cannot preserve container semantics")
			return preparedAttempt{}, &failure
		}
	}
	if convertedImages || convertedEmbeddings || mode == channel.RouteNative && (nativeMessagePassthrough || providerSupportsPassthrough(providerKind)) {
		body, sanitizedHeaders, err := sanitizeNativePassthroughRequest(spec, stream)
		if err == nil && mode == channel.RouteNative && providerKind == channel.ProviderDeepSeek {
			body, err = normalizeDeepSeekNativeRequest(body, spec.ClientProtocol)
		}
		if err == nil && mode == channel.RouteNative && providerKind == channel.ProviderAnthropic &&
			spec.Operation == execution.OperationChatCompletion && spec.ClientProtocol == protocol.Anthropic &&
			spec.ReasoningEffortOverridden {
			body, err = normalizeAnthropicNativeReasoning(body, effortFromAnthropicBody(body))
		}
		if err == nil && mode == channel.RouteNative &&
			(providerKind == channel.ProviderGemini || providerKind == channel.ProviderGoogleVertex) &&
			spec.ClientProtocol == protocol.Gemini && spec.Operation == execution.OperationChatCompletion &&
			spec.ReasoningEffortOverridden {
			body, err = gemini.NormalizeRawReasoningForModel(body, spec.UpstreamModel,
				gjson.GetBytes(body, "generationConfig.thinkingConfig.thinkingLevel").String())
		}
		if err != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid native request body")
			if spec.ClientProtocol == protocol.OpenAIImages || convertedEmbeddings {
				failure.Error.OriginHint = execution.ErrorOriginClient
				failure.Error.ScopeHint = execution.ErrorScopeRequest
				failure.Error.ReplaySafety = execution.ReplaySafetyUnknown
			}
			return preparedAttempt{}, &failure
		}
		passthroughPath := ""
		var embeddingConversion *geminiembedding.Conversion
		if convertedImages {
			body, err = geminiimage.ConvertRequest(body)
			if err != nil {
				var classified interface{ ConversionCode() string }
				if errors.As(err, &classified) {
					failure := notSentConversionFailure(classified.ConversionCode(), err.Error())
					return preparedAttempt{}, &failure
				}
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "unsupported Gemini image generation input")
				failure.Error.OriginHint, failure.Error.ScopeHint = execution.ErrorOriginClient, execution.ErrorScopeRequest
				return preparedAttempt{}, &failure
			}
			passthroughPath = "/models/" + url.PathEscape(spec.UpstreamModel) + ":generateContent"
		} else if convertedEmbeddings {
			var conversion geminiembedding.Conversion
			body, conversion, err = geminiembedding.ConvertRequest(body, spec.UpstreamModel)
			if err != nil {
				var classified interface{ ConversionCode() string }
				if errors.As(err, &classified) {
					failure := notSentConversionFailure(classified.ConversionCode(), err.Error())
					return preparedAttempt{}, &failure
				}
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "unsupported Gemini Embeddings input")
				failure.Error.OriginHint, failure.Error.ScopeHint = execution.ErrorOriginClient, execution.ErrorScopeRequest
				return preparedAttempt{}, &failure
			}
			passthroughPath = "/models/" + url.PathEscape(spec.UpstreamModel) + ":batchEmbedContents"
			var extras map[string]any
			if err = mergeConvertedParameterOverrides(spec, &extras); err == nil && len(extras) > 0 {
				var batch struct {
					Requests []map[string]any `json:"requests"`
				}
				err = json.Unmarshal(body, &batch)
				if err == nil {
					for _, item := range batch.Requests {
						for name, value := range extras {
							item[name] = value
						}
					}
					body, err = json.Marshal(batch)
				}
			}
			if err != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid configured embeddings parameters")
				return preparedAttempt{}, &failure
			}
			embeddingConversion = &conversion
		} else {
			passthroughPath, err = nativePassthroughPath(spec, providerKind)
		}
		if err != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid native request path")
			return preparedAttempt{}, &failure
		}
		passthroughHeaders := safePassthroughHeaders(sanitizedHeaders)
		passthroughUpstreamURL := ""
		if nativeMessagePassthrough && spec.ClientProtocol != protocol.Anthropic {
			passthroughUpstreamURL = r.fixedConfig.targetBaseURL
		}
		if providerKind == channel.ProviderOpenAICompatible &&
			(spec.ClientProtocol == protocol.OpenAICompletions || spec.ClientProtocol == protocol.OpenAIResponses) {
			passthroughUpstreamURL = r.fixedConfig.targetBaseURL
			passthroughPath = strings.TrimPrefix(passthroughPath, "/v1")
		}
		if providerKind == channel.ProviderMultiProtocolGateway &&
			(spec.ClientProtocol == protocol.OpenAICompletions ||
				spec.ClientProtocol == protocol.OpenAIResponses ||
				spec.ClientProtocol == protocol.OpenAIImages) {
			explicitPrefix, configured, prefixErr := targetBaseURL(resolved.TargetConfig)
			if prefixErr != nil || !configured {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid multi-protocol gateway root")
				return preparedAttempt{}, &failure
			}
			passthroughUpstreamURL = explicitPrefix
		}
		if spec.Operation == execution.OperationListModels && passthroughPath == "/v1/models" {
			base, configured, baseErr := targetBaseURL(resolved.TargetConfig)
			if baseErr == nil && configured {
				parsed, parseErr := url.Parse(base)
				if parseErr == nil {
					basePath := strings.TrimRight(parsed.Path, "/")
					if normalized, versioned := normalizeListModelsV1Prefix(basePath); versioned {
						passthroughPath = "/models"
						if normalized != basePath {
							parsed.Path, parsed.RawPath = normalized, ""
							passthroughUpstreamURL = parsed.String()
						}
					}
				}
			}
		}
		if spec.ClientProtocol == protocol.OpenAIImages {
			explicitPrefix, _, prefixErr := targetBaseURL(resolved.TargetConfig)
			if prefixErr != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid native request prefix")
				failure.Error.OriginHint = execution.ErrorOriginClient
				failure.Error.ScopeHint = execution.ErrorScopeRequest
				failure.Error.ReplaySafety = execution.ReplaySafetyUnknown
				return preparedAttempt{}, &failure
			}
			if providerKind == channel.ProviderOpenAICompatible {
				passthroughUpstreamURL = explicitPrefix
				passthroughPath, err = openAIImagesPrefixPath(spec.Path)
				if err != nil {
					failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid native request path")
					return preparedAttempt{}, &failure
				}
			}
		}
		if providerKind == channel.ProviderGoogleVertex {
			if passthroughHeaders == nil {
				passthroughHeaders = make(map[string]string, 1)
			}
			if passthroughHeaders["Content-Type"] == "" {
				passthroughHeaders["Content-Type"] = "application/json"
			}
		}
		upstreamProtocol := spec.ClientProtocol
		if convertedImages {
			upstreamProtocol = protocol.Gemini
			passthroughHeaders["Accept-Encoding"] = "identity"
		}
		if convertedEmbeddings {
			upstreamProtocol = protocol.GeminiEmbeddings
			passthroughHeaders["Content-Type"] = "application/json"
			passthroughHeaders["Accept-Encoding"] = "identity"
		}
		return preparedAttempt{
			provider:         provider,
			mode:             mode,
			upstreamProtocol: upstreamProtocol,
			passthrough: &schemas.BifrostPassthroughRequest{
				Provider:    provider,
				Model:       spec.UpstreamModel,
				Method:      spec.Method,
				Path:        passthroughPath,
				RawQuery:    safeQuery,
				UpstreamURL: passthroughUpstreamURL,
				Body:        body,
				SafeHeaders: passthroughHeaders,
			},
			directKey:           directKey,
			secrets:             secrets,
			embeddingConversion: embeddingConversion,
		}, nil
	}
	if spec.ClientProtocol == protocol.Anthropic && spec.Operation == execution.OperationChatCompletion &&
		dialect.AnthropicRequestsZeroOutput(spec.Body) {
		failure := notSentConversionFailure(
			execution.ErrorCodeCriticalSemanticLoss,
			"typed conversion cannot preserve Anthropic zero-output semantics",
		)
		failure.Error.OriginHint = execution.ErrorOriginInternal
		failure.Error.ScopeHint = execution.ErrorScopeGroup
		return preparedAttempt{}, &failure
	}
	if spec.Operation == execution.OperationListModels {
		typedURL, upstreamProtocol, targetErr := convertedListModelsTarget(providerKind, customTargetBaseURL, safeQuery)
		if targetErr != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid compatible channel target")
			return preparedAttempt{}, &failure
		}
		return preparedAttempt{
			provider:          provider,
			mode:              mode,
			upstreamProtocol:  upstreamProtocol,
			listModelsRequest: &schemas.BifrostListModelsRequest{Provider: provider},
			typedURL:          typedURL,
			clientProtocol:    spec.ClientProtocol,
			directKey:         directKey,
			secrets:           secrets,
		}, nil
	}
	if spec.Operation == execution.OperationCountTokens ||
		spec.Operation == execution.OperationResponsesInputTokens {
		request, conversionErr := buildConvertedResponsesRequest(spec, provider)
		if conversionErr != nil {
			var classified interface{ ConversionCode() string }
			if errors.As(conversionErr, &classified) {
				failure := notSentConversionFailure(classified.ConversionCode(), conversionErr.Error())
				return preparedAttempt{}, &failure
			}
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, conversionErr.Error())
			return preparedAttempt{}, &failure
		}
		if spec.RouteMode == execution.RouteConverted {
			toolPrepared, needsToolHistoryCheck, toolConstraintsValid := prepareConvertedToolConstraints(
				spec.ClientProtocol,
				providerKind,
				spec.UpstreamModel,
				preparedAttempt{responsesRequest: request},
			)
			if !toolConstraintsValid {
				failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, "conversion cannot preserve requested tools or tool choice")
				return preparedAttempt{}, &failure
			}
			if needsToolHistoryCheck && !convertedTargetPreservesToolHistory(providerKind, spec.UpstreamModel, toolPrepared.responsesRequest) {
				failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, "conversion cannot preserve requested tool history")
				return preparedAttempt{}, &failure
			}
			request = toolPrepared.responsesRequest
		}
		typedURL, upstreamProtocol, targetErr := countTokensTypedTarget(
			providerKind,
			customTargetBaseURL,
			spec.UpstreamModel,
			safeQuery,
		)
		if targetErr != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid count tokens target")
			return preparedAttempt{}, &failure
		}
		return preparedAttempt{
			provider:           provider,
			mode:               mode,
			upstreamProtocol:   upstreamProtocol,
			countTokensRequest: request,
			typedURL:           typedURL,
			clientProtocol:     spec.ClientProtocol,
			directKey:          directKey,
			secrets:            secrets,
		}, nil
	}
	if spec.ClientProtocol != protocol.OpenAICompletions || spec.Operation != execution.OperationChatCompletion {
		request, conversionErr := buildConvertedResponsesRequest(spec, provider)
		if conversionErr != nil {
			var classified interface{ ConversionCode() string }
			if errors.As(conversionErr, &classified) {
				failure := notSentConversionFailure(classified.ConversionCode(), conversionErr.Error())
				return preparedAttempt{}, &failure
			}
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, conversionErr.Error())
			return preparedAttempt{}, &failure
		}
		typedURL, upstreamProtocol, targetErr := convertedTypedTarget(providerKind, customTargetBaseURL, spec.UpstreamModel, true, stream, safeQuery)
		if targetErr == nil && mode == channel.RouteNative && providerKind == channel.ProviderDeepSeek {
			typedURL, upstreamProtocol, targetErr = deepSeekNativeTypedTarget(customTargetBaseURL, spec.ClientProtocol, safeQuery)
		}
		if targetErr != nil {
			failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid compatible channel target")
			return preparedAttempt{}, &failure
		}
		return finishConvertedPreparation(spec, providerKind, preparedAttempt{
			provider:         provider,
			mode:             mode,
			upstreamProtocol: upstreamProtocol,
			responsesRequest: request,
			typedURL:         typedURL,
			clientProtocol:   spec.ClientProtocol,
			directKey:        directKey,
			secrets:          secrets,
		})
	}

	var openAIRequest openai.OpenAIChatRequest
	if err := json.Unmarshal(spec.Body, &openAIRequest); err != nil {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid OpenAI chat request body")
		return preparedAttempt{}, &failure
	}
	conversionContext := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	request := openAIRequest.ToBifrostChatRequest(conversionContext)
	conversionContext.Cancel()
	if request == nil || request.Input == nil {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "OpenAI chat messages are required")
		return preparedAttempt{}, &failure
	}
	request.Provider = provider
	request.Model = spec.UpstreamModel
	request.Fallbacks = nil
	request.RawRequestBody = nil
	if request.Params == nil {
		request.Params = &schemas.ChatParameters{}
	}
	if err := mergeConvertedParameterOverrides(spec, &request.Params.ExtraParams); err != nil {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, err.Error())
		return preparedAttempt{}, &failure
	}
	if request.Params != nil && request.Params.ExtraParams != nil {
		delete(request.Params.ExtraParams, "provider")
		delete(request.Params.ExtraParams, "fallback")
		delete(request.Params.ExtraParams, "fallbacks")
	}
	typedURL, upstreamProtocol, err := convertedTypedTarget(providerKind, customTargetBaseURL, spec.UpstreamModel, false, stream, safeQuery)
	if err != nil {
		failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid compatible channel target")
		return preparedAttempt{}, &failure
	}
	return finishConvertedPreparation(spec, providerKind, preparedAttempt{
		provider: provider, mode: mode, upstreamProtocol: upstreamProtocol, request: request, typedURL: typedURL,
		clientProtocol: spec.ClientProtocol, directKey: directKey, secrets: secrets,
	})
}

func newProbeRequest(
	spec execution.AttemptSpec,
	provider schemas.ModelProvider,
	providerKind channel.ProviderKind,
	model string,
	maxOutputTokens int,
) *schemas.BifrostChatRequest {
	content := probePromptText(spec)
	params := &schemas.ChatParameters{MaxCompletionTokens: schemas.Ptr(maxOutputTokens)}
	if spec.Operation == execution.OperationModelTrace {
		effort := modelTraceReasoningEffort
		if spec.ClientProtocol == protocol.OpenAIResponses {
			effort = modelTraceResponsesEffort(provider, model)
		}
		params.Reasoning = &schemas.ChatReasoning{Effort: schemas.Ptr(effort)}
	}
	if providerKind == channel.ProviderOpenAICompatible ||
		providerKind == channel.ProviderMultiProtocolGateway {
		// OpenAI-compatible endpoints are not guaranteed to understand
		// max_completion_tokens, so send the legacy max_tokens field instead.
		params.MaxCompletionTokens = nil
		params.ExtraParams = map[string]any{"max_tokens": maxOutputTokens}
	}
	return &schemas.BifrostChatRequest{
		Provider: provider,
		Model:    model,
		Input: []schemas.ChatMessage{{
			Role: schemas.ChatMessageRoleUser,
			Content: &schemas.ChatMessageContent{
				ContentStr: &content,
			},
		}},
		Params: params,
	}
}

func marshalNativeProbeBody(
	spec execution.AttemptSpec,
	clientProtocol protocol.Protocol,
	model string,
	maxOutputTokens int,
) ([]byte, error) {
	var payload map[string]any
	switch clientProtocol {
	case protocol.Anthropic:
		payload = map[string]any{
			"model":      model,
			"max_tokens": maxOutputTokens,
			"messages": []map[string]any{{
				"role": "user", "content": probePromptText(spec),
			}},
		}
	case protocol.Gemini:
		payload = map[string]any{
			"contents": []map[string]any{{
				"role": "user", "parts": []map[string]string{{"text": probePromptText(spec)}},
			}},
			"generationConfig": map[string]int{"maxOutputTokens": maxOutputTokens},
		}
	default:
		return nil, fmt.Errorf("unsupported native probe protocol %q", clientProtocol)
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	return applyModelTraceEffort(spec, clientProtocol, body)
}

func modelTraceResponsesEffort(provider schemas.ModelProvider, model string) string {
	var fallback *schemas.EffortControl
	// Only documented model IDs, not arbitrary aliases or similarly named models.
	if (provider == schemas.OpenAI && (model == "gpt-5-pro" || model == "gpt-5-pro-2025-10-06")) ||
		(provider == schemas.OpenRouter && (model == "openai/gpt-5-pro" || model == "openai/gpt-5-pro-2025-10-06")) {
		fallback = &schemas.EffortControl{Levels: []string{schemas.ReasoningEffortHigh}}
	}
	return schemas.ResolveModelCaps(provider, model).NormalizeReasoningEffort(modelTraceReasoningEffort, fallback)
}

func applyModelTraceEffort(spec execution.AttemptSpec, clientProtocol protocol.Protocol, body []byte) ([]byte, error) {
	if spec.Operation != execution.OperationModelTrace {
		return body, nil
	}
	if clientProtocol == protocol.Anthropic {
		caps := schemas.ResolveModelCaps(schemas.Anthropic, spec.UpstreamModel)
		if !caps.SupportsNativeEffort(anthropic.DefaultSupportsNativeEffort(caps.Model())) {
			maxTokens := int(gjson.GetBytes(body, "max_tokens").Int())
			if maxTokens <= anthropic.MinimumReasoningMaxTokens {
				return body, nil
			}
			budget, err := providerutils.GetBudgetTokensFromReasoningEffort(modelTraceReasoningEffort, anthropic.MinimumReasoningMaxTokens, maxTokens)
			if err != nil {
				return nil, err
			}
			return sjson.SetBytes(body, "thinking", map[string]any{"type": "enabled", "budget_tokens": budget})
		}
	}
	if clientProtocol == protocol.Gemini {
		provider := schemas.Gemini
		if channel.ID(spec.ChannelID) == channel.GoogleVertex {
			provider = schemas.Vertex
		}
		caps := schemas.ResolveModelCaps(provider, spec.UpstreamModel)
		// Keep the fallback aligned with the SDK's defaultSupportsReasoning.
		model := strings.ToLower(caps.Model())
		index := strings.Index(model, "gemini-")
		gemini3Plus := index >= 0 && len(model) > index+7 && model[index+7] >= '3' && model[index+7] <= '9'
		fallback := strings.Contains(model, "thinking") || strings.Contains(model, "gemini-2.5") || gemini3Plus
		if !caps.SupportsReasoning(fallback) {
			return body, nil
		}
	}
	effort := modelTraceReasoningEffort
	if clientProtocol == protocol.OpenAIResponses {
		effort = modelTraceResponsesEffort(schemas.OpenAI, spec.UpstreamModel)
	}
	body, _, err := dialect.SetReasoningEffort(body, effort, clientProtocol)
	if err == nil && clientProtocol == protocol.Gemini {
		body, err = gemini.NormalizeRawReasoningForModel(body, spec.UpstreamModel, modelTraceReasoningEffort)
		if err != nil {
			return nil, err
		}
		budget := gjson.GetBytes(body, "generationConfig.thinkingConfig.thinkingBudget").Int()
		output := gjson.GetBytes(body, "generationConfig.maxOutputTokens").Int()
		if budget > 0 && output > 0 {
			provider := schemas.Gemini
			if channel.ID(spec.ChannelID) == channel.GoogleVertex {
				provider = schemas.Vertex
			}
			cap := int64(schemas.ResolveModelCaps(provider, spec.UpstreamModel).MaxOutputTokens(0))
			total := output + budget
			if total < output || (cap > 0 && total > cap) {
				return sjson.DeleteBytes(body, "generationConfig.thinkingConfig")
			}
			body, err = sjson.SetBytes(body, "generationConfig.maxOutputTokens", total)
		}
	}
	return body, err
}

func providerSupportsPassthrough(providerKind channel.ProviderKind) bool {
	switch providerKind {
	case channel.ProviderOpenAI, channel.ProviderAnthropic, channel.ProviderGemini, channel.ProviderGoogleVertex:
		return true
	case channel.ProviderMultiProtocolGateway:
		return true
	case channel.ProviderOpenAICompatible:
		return true
	default:
		return false
	}
}

func providerKindNativeForClient(providerKind channel.ProviderKind, clientProtocol protocol.Protocol) bool {
	switch providerKind {
	case channel.ProviderOpenAI, channel.ProviderOpenAICompatible, channel.ProviderMultiProtocolGateway:
		return clientProtocol == protocol.OpenAICompletions || clientProtocol == protocol.OpenAIResponses ||
			clientProtocol == protocol.OpenAIImages || clientProtocol == protocol.OpenAIEmbeddings ||
			(providerKind == channel.ProviderMultiProtocolGateway &&
				(clientProtocol == protocol.Anthropic || clientProtocol == protocol.Gemini ||
					clientProtocol == protocol.GeminiEmbeddings))
	case channel.ProviderAnthropic:
		return clientProtocol == protocol.Anthropic
	case channel.ProviderGemini:
		return clientProtocol == protocol.Gemini || clientProtocol == protocol.GeminiEmbeddings
	case channel.ProviderGoogleVertex:
		return clientProtocol == protocol.Gemini
	case channel.ProviderOpenRouter:
		return clientProtocol == protocol.OpenAICompletions || clientProtocol == protocol.OpenAIResponses ||
			clientProtocol == protocol.OpenAIEmbeddings
	case channel.ProviderDeepSeek, channel.ProviderGroq, channel.ProviderXAI:
		return clientProtocol == protocol.OpenAICompletions || clientProtocol == protocol.OpenAIResponses
	default:
		return false
	}
}

func supportedRequestShape(spec execution.AttemptSpec, stream bool) bool {
	if spec.Operation == execution.OperationListModels {
		if stream || spec.Method != http.MethodGet {
			return false
		}
		switch spec.ClientProtocol {
		case protocol.OpenAICompletions, protocol.Anthropic:
			return spec.Path == "/v1/models"
		case protocol.Gemini:
			return spec.Path == "/v1beta/models"
		default:
			return false
		}
	}
	if spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace {
		if stream || strings.TrimSpace(spec.UpstreamModel) == "" || spec.Method != "" ||
			spec.Path != "" || len(spec.Query) != 0 || spec.RawQuery != "" || len(spec.Body) != 0 {
			return false
		}
		// Probes are generative-only: Embeddings and Rerank must never be probed.
		switch spec.ClientProtocol {
		case protocol.OpenAICompletions, protocol.OpenAIResponses, protocol.Anthropic, protocol.Gemini, protocol.GeminiEmbeddings, protocol.OpenAIEmbeddings, protocol.Rerank:
			return true
		default:
			return false
		}
	}
	switch spec.ClientProtocol {
	case protocol.OpenAICompletions:
		return spec.Operation == execution.OperationChatCompletion &&
			spec.Method == http.MethodPost && spec.Path == openAIChatPath
	case protocol.OpenAIResponses:
		switch spec.Operation {
		case execution.OperationResponsesCreate:
			return spec.Method == http.MethodPost && spec.Path == "/v1/responses"
		case execution.OperationResponsesRetrieve:
			return spec.Method == http.MethodGet && validResponsesResourcePath(spec.Path, "")
		case execution.OperationResponsesDelete:
			return !stream && spec.Method == http.MethodDelete && validResponsesResourcePath(spec.Path, "")
		case execution.OperationResponsesCancel:
			return !stream && spec.Method == http.MethodPost && validResponsesResourcePath(spec.Path, "cancel")
		case execution.OperationResponsesInputItems:
			return !stream && spec.Method == http.MethodGet && validResponsesResourcePath(spec.Path, "input_items")
		case execution.OperationResponsesCompact:
			return !stream && spec.Method == http.MethodPost && spec.Path == "/v1/responses/compact"
		case execution.OperationResponsesInputTokens:
			return !stream && spec.Method == http.MethodPost && spec.Path == "/v1/responses/input_tokens"
		case execution.OperationResponsesPassthrough:
			return validResponsesPassthroughShape(spec, stream)
		}
	case protocol.OpenAIImages:
		convertedGeneration := spec.RouteMode == execution.RouteConverted && spec.Operation == execution.OperationImagesGenerate
		if (spec.RouteMode != execution.RouteNative && !convertedGeneration) || spec.Method != http.MethodPost {
			return false
		}
		switch spec.Operation {
		case execution.OperationImagesGenerate:
			return spec.Path == "/v1/images/generations"
		case execution.OperationImagesEdit:
			return spec.Path == "/v1/images/edits"
		default:
			return false
		}
	case protocol.Rerank:
		return !stream && spec.RouteMode == execution.RouteNative && spec.Operation == execution.OperationRerank && spec.Method == http.MethodPost && spec.Path == "/v1/rerank"
	case protocol.OpenAIEmbeddings:
		return !stream && (spec.RouteMode == execution.RouteNative || spec.RouteMode == execution.RouteConverted) &&
			spec.Operation == execution.OperationEmbeddingsCreate &&
			spec.Method == http.MethodPost && spec.Path == "/v1/embeddings"
	case protocol.GeminiEmbeddings:
		return !stream && spec.RouteMode == execution.RouteNative &&
			spec.Operation == execution.OperationEmbeddingsCreate && spec.Method == http.MethodPost &&
			(validGeminiGeneratePath(spec.Path, "embedContent") || validGeminiGeneratePath(spec.Path, "batchEmbedContents"))
	case protocol.Anthropic:
		return spec.Method == http.MethodPost &&
			((spec.Operation == execution.OperationChatCompletion && spec.Path == "/v1/messages") ||
				(!stream && spec.Operation == execution.OperationCountTokens && spec.Path == "/v1/messages/count_tokens"))
	case protocol.Gemini:
		if spec.Method != http.MethodPost {
			return false
		}
		if spec.Operation == execution.OperationCountTokens {
			return !stream && validGeminiGeneratePath(spec.Path, "countTokens")
		}
		if spec.Operation != execution.OperationChatCompletion {
			return false
		}
		action := "generateContent"
		if stream {
			action = "streamGenerateContent"
		}
		return validGeminiGeneratePath(spec.Path, action)
	}
	return false
}

func openAIImagesPrefixPath(path string) (string, error) {
	result, ok := strings.CutPrefix(path, "/v1")
	if !ok || (result != "/images/generations" && result != "/images/edits") {
		return "", fmt.Errorf("invalid OpenAI Images path")
	}
	return result, nil
}

func normalizeImagesAttemptResult(spec execution.AttemptSpec, result *execution.AttemptResult) {
	if result == nil || spec.ClientProtocol != protocol.OpenAIImages {
		return
	}
	if spec.RouteMode != execution.RouteConverted {
		result.Usage = nil
	}
	if openAIResponseModel(result.Body, "") == "" {
		result.Model = ""
	}
	if result.Error != nil && result.Error.ReplaySafety == "" {
		result.Error.ReplaySafety = execution.ReplaySafetyUnknown
	}
}

func normalizeImagesStreamResult(spec execution.AttemptSpec, result *execution.StreamResult) {
	if result == nil || spec.ClientProtocol != protocol.OpenAIImages {
		return
	}
	result.Usage = nil
	result.Model = ""
	if result.Error != nil && result.Error.ReplaySafety == "" {
		result.Error.ReplaySafety = execution.ReplaySafetyUnknown
	}
}

func validResponsesPassthroughShape(spec execution.AttemptSpec, stream bool) bool {
	remainder, ok := strings.CutPrefix(spec.Path, "/v1/responses/")
	if !ok || remainder == "" {
		return false
	}
	switch spec.Method {
	case http.MethodOptions, http.MethodConnect, http.MethodTrace:
		return false
	case http.MethodHead:
		return !stream
	default:
		return true
	}
}

func validGeminiGeneratePath(path, action string) bool {
	prefix := "/v1beta/models/"
	remainder, ok := strings.CutPrefix(path, prefix)
	if !ok {
		return false
	}
	model, suffix, ok := strings.Cut(remainder, ":")
	return ok && suffix == action && validResourceID(model) && !strings.Contains(model, "/")
}

func nativePassthroughPath(spec execution.AttemptSpec, providerKind channel.ProviderKind) (string, error) {
	switch providerKind {
	case channel.ProviderOpenAI, channel.ProviderOpenAICompatible:
		return spec.Path, nil
	case channel.ProviderMultiProtocolGateway:
		if spec.ClientProtocol != protocol.Gemini && spec.ClientProtocol != protocol.GeminiEmbeddings {
			return spec.Path, nil
		}
		if spec.Operation == execution.OperationListModels {
			return spec.Path, nil
		}
		marker := "/models/"
		modelStart := strings.Index(spec.Path, marker)
		colon := strings.LastIndex(spec.Path, ":")
		if modelStart < 0 || colon <= modelStart+len(marker) {
			return "", fmt.Errorf("invalid multi-protocol gateway Gemini model path")
		}
		return spec.Path[:modelStart+len(marker)] + url.PathEscape(spec.UpstreamModel) + spec.Path[colon:], nil
	case channel.ProviderAnthropic:
		return spec.Path, nil
	case channel.ProviderDeepSeek:
		path, _, err := deepSeekNativeTypedTarget("", spec.ClientProtocol, "")
		return path, err
	case channel.ProviderOpenRouter, channel.ProviderGroq, channel.ProviderXAI:
		return spec.Path, nil
	case channel.ProviderGemini:
		path, ok := strings.CutPrefix(spec.Path, "/v1beta")
		if !ok || path == "" {
			return "", fmt.Errorf("invalid Gemini path")
		}
		if spec.Operation == execution.OperationListModels {
			if path != "/models" {
				return "", fmt.Errorf("invalid Gemini models path")
			}
			return path, nil
		}
		marker := "/models/"
		modelStart := strings.Index(path, marker)
		colon := strings.LastIndex(path, ":")
		if modelStart < 0 || colon <= modelStart+len(marker) {
			return "", fmt.Errorf("invalid Gemini model path")
		}
		return path[:modelStart+len(marker)] + url.PathEscape(spec.UpstreamModel) + path[colon:], nil
	case channel.ProviderGoogleVertex:
		colon := strings.LastIndex(spec.Path, ":")
		if colon < 0 || colon == len(spec.Path)-1 {
			return "", fmt.Errorf("invalid Vertex Gemini path")
		}
		return vertexNativeGeminiPath(spec.UpstreamModel, spec.Path[colon+1:])
	default:
		return "", fmt.Errorf("unsupported native channel")
	}
}

func vertexNativeGeminiPath(model, action string) (string, error) {
	model, ok := channel.NormalizeVertexGeminiModel(model)
	if !ok || (action != "generateContent" && action != "streamGenerateContent") {
		return "", fmt.Errorf("invalid Vertex Gemini target")
	}
	if allDigitsASCII(model) {
		return "/endpoints/" + url.PathEscape(model) + ":" + action, nil
	}
	return "/publishers/google/models/" + url.PathEscape(model) + ":" + action, nil
}

func allDigitsASCII(value string) bool {
	if value == "" {
		return false
	}
	for index := 0; index < len(value); index++ {
		if value[index] < '0' || value[index] > '9' {
			return false
		}
	}
	return true
}

func validResponsesResourcePath(path, action string) bool {
	remainder, ok := strings.CutPrefix(path, "/v1/responses/")
	if !ok || remainder == "" {
		return false
	}
	parts := strings.Split(remainder, "/")
	if action == "" {
		return len(parts) == 1 && validResourceID(parts[0])
	}
	return len(parts) == 2 && validResourceID(parts[0]) && parts[1] == action
}

func validResourceID(value string) bool {
	return value != "" && value != "." && value != ".." && !strings.ContainsAny(value, "\\?#")
}

func customProviderKey(baseProvider schemas.ModelProvider, baseURL string) schemas.ModelProvider {
	digest := sha256.Sum256([]byte(string(baseProvider) + "\x00" + baseURL))
	return schemas.ModelProvider("gptload-custom-" + hex.EncodeToString(digest[:]))
}

func directKeyForAttempt(
	spec execution.AttemptSpec,
	providerKind channel.ProviderKind,
	targetConfig json.RawMessage,
	credential channel.Credential,
) (schemas.Key, []string, error) {
	key := schemas.Key{
		ID:     fmt.Sprintf("%d:%d:%d", spec.Credential.ID, spec.Credential.IdentityGeneration, spec.Credential.Version),
		Name:   "selected credential",
		Models: schemas.WhiteList{"*"},
		Weight: 1,
	}
	secrets := credentialSecrets(credential)
	apiKey, _ := credential.Value("api_key")
	switch providerKind {
	case channel.ProviderOpenAI, channel.ProviderAnthropic, channel.ProviderGemini, channel.ProviderMultiProtocolGateway,
		channel.ProviderDeepSeek, channel.ProviderOpenRouter, channel.ProviderGroq, channel.ProviderXAI,
		channel.ProviderOpenAICompatible:
		if apiKey == "" {
			return schemas.Key{}, nil, fmt.Errorf("api_key is required")
		}
		key.Value = plainSecret(apiKey)
	case channel.ProviderAzureOpenAI:
		var target struct {
			Endpoint string `json:"endpoint"`
		}
		if json.Unmarshal(targetConfig, &target) != nil || target.Endpoint == "" {
			return schemas.Key{}, nil, fmt.Errorf("azure endpoint is required")
		}
		key.AzureKeyConfig = &schemas.AzureKeyConfig{Endpoint: plainSecret(target.Endpoint)}
		if apiKey != "" {
			key.Value = plainSecret(apiKey)
		} else {
			clientID, clientOK := credential.Value("client_id")
			clientSecret, secretOK := credential.Value("client_secret")
			tenantID, tenantOK := credential.Value("tenant_id")
			if !clientOK || !secretOK || !tenantOK {
				return schemas.Key{}, nil, fmt.Errorf("complete Entra credentials are required")
			}
			key.AzureKeyConfig.ClientID = plainSecretPtr(clientID)
			key.AzureKeyConfig.ClientSecret = plainSecretPtr(clientSecret)
			key.AzureKeyConfig.TenantID = plainSecretPtr(tenantID)
		}
	case channel.ProviderAWSBedrock:
		var target struct {
			Region string `json:"region"`
		}
		if json.Unmarshal(targetConfig, &target) != nil || target.Region == "" {
			return schemas.Key{}, nil, fmt.Errorf("Bedrock region is required")
		}
		config := &schemas.BedrockKeyConfig{Region: plainSecretPtr(target.Region)}
		if apiKey != "" {
			key.Value = plainSecret(apiKey)
		} else {
			if value, ok := credential.Value("access_key"); ok {
				config.AccessKey = plainSecret(value)
			}
			if value, ok := credential.Value("secret_key"); ok {
				config.SecretKey = plainSecret(value)
			}
			config.SessionToken = optionalPlainSecret(credential, "session_token")
			config.RoleARN = optionalPlainSecret(credential, "role_arn")
			config.ExternalID = optionalPlainSecret(credential, "external_id")
			config.RoleSessionName = optionalPlainSecret(credential, "session_name")
			if config.RoleARN != nil && config.RoleARN.GetValue() != "" {
				sessionName := bedrockRoleSessionName(config.RoleSessionName, spec.Credential)
				config.RoleSessionName = plainSecretPtr(sessionName)
				secrets = appendUniqueString(secrets, sessionName)
			}
		}
		key.BedrockKeyConfig = config
	case channel.ProviderGoogleVertex:
		var target struct {
			Location string `json:"location"`
		}
		if json.Unmarshal(targetConfig, &target) != nil {
			return schemas.Key{}, nil, fmt.Errorf("Vertex location is invalid")
		}
		if target.Location == "" {
			target.Location = "global"
		}
		serviceAccount, ok := credential.Value("service_account_json")
		if !ok || serviceAccount == "" {
			return schemas.Key{}, nil, fmt.Errorf("Vertex service account is required")
		}
		var account struct {
			ProjectID string `json:"project_id"`
		}
		if json.Unmarshal([]byte(serviceAccount), &account) != nil || strings.TrimSpace(account.ProjectID) == "" {
			return schemas.Key{}, nil, fmt.Errorf("Vertex service account project is required")
		}
		account.ProjectID = strings.TrimSpace(account.ProjectID)
		key.VertexKeyConfig = &schemas.VertexKeyConfig{
			ProjectID:       plainSecret(account.ProjectID),
			Region:          plainSecret(target.Location),
			AuthCredentials: plainSecret(serviceAccount),
		}
	default:
		return schemas.Key{}, nil, fmt.Errorf("unsupported provider kind")
	}
	return key, secrets, nil
}

func plainSecret(value string) schemas.SecretVar {
	return schemas.SecretVar{Val: value, SecretType: schemas.SecretTypePlainText}
}

func plainSecretPtr(value string) *schemas.SecretVar {
	secret := plainSecret(value)
	return &secret
}

func optionalPlainSecret(credential channel.Credential, field string) *schemas.SecretVar {
	value, ok := credential.Value(field)
	if !ok || value == "" {
		return nil
	}
	return plainSecretPtr(value)
}

func bedrockRoleSessionName(
	original *schemas.SecretVar,
	credential execution.CredentialSnapshot,
) string {
	base := "bifrost-session"
	if original != nil && original.GetValue() != "" {
		base = original.GetValue()
	}
	digest := sha256.Sum256([]byte(fmt.Sprintf(
		"%d:%d",
		credential.ID,
		credential.IdentityGeneration,
	)))
	suffix := "-gl-" + hex.EncodeToString(digest[:8])
	if maximum := 64 - len(suffix); len(base) > maximum {
		base = base[:maximum]
	}
	return base + suffix
}

func appendUniqueString(values []string, value string) []string {
	if value == "" {
		return values
	}
	for _, existing := range values {
		if existing == value {
			return values
		}
	}
	return append(values, value)
}

func credentialSecrets(credential channel.Credential) []string {
	fields := []string{
		"api_key", "client_id", "client_secret", "tenant_id", "access_key", "secret_key",
		"session_token", "role_arn", "external_id", "session_name", "service_account_json",
	}
	seen := make(map[string]struct{}, len(fields))
	result := make([]string, 0, len(fields))
	appendSecret := func(value string) {
		if value == "" {
			return
		}
		if _, exists := seen[value]; exists {
			return
		}
		seen[value] = struct{}{}
		result = append(result, value)
	}
	for _, field := range fields {
		value, ok := credential.Value(field)
		if !ok {
			continue
		}
		appendSecret(value)
		if field == "service_account_json" {
			var object map[string]json.RawMessage
			if json.Unmarshal([]byte(value), &object) == nil {
				for _, nestedField := range []string{"private_key", "private_key_id", "client_email"} {
					var nested string
					if json.Unmarshal(object[nestedField], &nested) == nil {
						appendSecret(nested)
					}
				}
			}
		}
	}
	return result
}

func (r *Runtime) newSDKContext(parent context.Context, spec execution.AttemptSpec, directKey schemas.Key) *schemas.BifrostContext {
	bifrostContext := schemas.NewBifrostContext(parent, schemas.NoDeadline)
	bifrostContext.SetValue(schemas.BifrostContextKeyRequestID, spec.RequestID)
	bifrostContext.SetValue(schemas.BifrostContextKeyDirectKey, directKey)
	// The gateway owns retries and their request-wide budget; an SDK fail-soft
	// retry would silently issue another provider attempt with rewritten input.
	bifrostContext.SetValue(schemas.BifrostContextKeyDisableReasoningStripRetry, true)
	// The fork in third_party/bifrost-core reads the request-scoped raw HTTP
	// observer and attempt identity from these same string keys. They are set
	// here so every fasthttp/net-http send performed by the SDK for this
	// attempt is observed under spec.AttemptID. Without an observer the keys
	// are absent and the fork's observation code is a no-op.
	if observer := execution.HTTPObserverFromContext(parent); observer != nil {
		bifrostContext.SetValue(execution.HTTPObserverContextKey, observer)
	}
	bifrostContext.SetValue(execution.HTTPAttemptIDContextKey, spec.AttemptID)
	bifrostContext.SetValue(
		schemas.BifrostContextKeyLargeResponseThreshold,
		r.unaryResponseBodyLimit(spec),
	)
	if spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace {
		bifrostContext.SetValue(schemas.BifrostContextKeyAllowPerRequestRawOverride, true)
		bifrostContext.SetValue(schemas.BifrostContextKeySendBackRawResponse, true)
	}
	if spec.Operation == execution.OperationChatCompletion &&
		r.providerKind(spec) == channel.ProviderDeepSeek &&
		spec.ClientProtocol == protocol.Anthropic {
		bifrostContext.SetValue(schemas.BifrostContextKeyPassthroughExtraParams, true)
	}
	if (spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace) &&
		(r.providerKind(spec) == channel.ProviderOpenAICompatible ||
			r.providerKind(spec) == channel.ProviderMultiProtocolGateway) {
		// Multi-protocol gateways serialize the same OpenAI-compatible Chat wire
		// as OpenAICompatible, so their probe's legacy max_tokens in ExtraParams
		// must pass through the same way.
		bifrostContext.SetValue(schemas.BifrostContextKeyPassthroughExtraParams, true)
	}
	if spec.Timeouts.StreamIdle > 0 {
		bifrostContext.SetValue(schemas.BifrostContextKeyStreamIdleTimeout, spec.Timeouts.StreamIdle)
	}
	if headers := safeRequestHeaders(spec.Header); len(headers) > 0 {
		bifrostContext.SetValue(schemas.BifrostContextKeyExtraHeaders, headers)
	}
	return bifrostContext
}

func (r *Runtime) providerKind(spec execution.AttemptSpec) channel.ProviderKind {
	if r == nil || r.registry == nil {
		return ""
	}
	providerKind, _ := r.registry.ProviderKind(channel.ID(spec.ChannelID))
	return providerKind
}

func (r *Runtime) newStreamingSDKContext(parent context.Context, spec execution.AttemptSpec, directKey schemas.Key) *schemas.BifrostContext {
	bifrostContext := r.newSDKContext(parent, spec, directKey)
	if spec.Timeouts.StreamIdle > 0 {
		// GPT-Load owns the user-facing chunk deadline; Bifrost remains a later raw-read backstop.
		bifrostContext.SetValue(
			schemas.BifrostContextKeyStreamIdleTimeout,
			streamingSDKIdleGuard(spec.Timeouts.StreamIdle),
		)
	}
	return bifrostContext
}

func streamingSDKIdleGuard(configured time.Duration) time.Duration {
	maximum := time.Duration(math.MaxInt64)
	if configured > maximum-streamingSDKIdleGuardGrace {
		return maximum
	}
	return configured + streamingSDKIdleGuardGrace
}

func largeUnaryResponseFailure(bifrostContext *schemas.BifrostContext) *execution.AttemptResult {
	if bifrostContext == nil {
		return nil
	}
	large, _ := bifrostContext.Value(schemas.BifrostContextKeyLargeResponseMode).(bool)
	if !large {
		return nil
	}
	if reader, ok := bifrostContext.Value(schemas.BifrostContextKeyLargeResponseReader).(io.Closer); ok && reader != nil {
		_ = reader.Close()
	}
	headers := responseHeaders(nil, bifrostContext, false)
	result := startedUnaryFailure(
		http.StatusOK,
		headers,
		execution.ErrorKindInternal,
		"upstream response exceeds size limit",
	)
	return &result
}

func safeRequestHeaders(source http.Header) map[string][]string {
	if len(source) == 0 {
		return nil
	}
	result := make(map[string][]string)
	for name, values := range source {
		canonical := http.CanonicalHeaderKey(name)
		if !safeUpstreamRequestHeader(canonical) {
			continue
		}
		result[canonical] = append([]string(nil), values...)
	}
	return result
}

func safePassthroughHeaders(source http.Header) map[string]string {
	if len(source) == 0 {
		return nil
	}
	result := make(map[string]string)
	for name, values := range source {
		canonical := http.CanonicalHeaderKey(name)
		if !safeUpstreamRequestHeader(canonical) || len(values) == 0 {
			continue
		}
		result[canonical] = strings.Join(values, ", ")
	}
	return result
}

func safeUpstreamQuery(source url.Values) url.Values {
	if len(source) == 0 {
		return nil
	}
	result := make(url.Values)
	for key, values := range source {
		if unsafeUpstreamQueryKey(key) {
			continue
		}
		result[key] = append([]string(nil), values...)
	}
	return result
}

func safeRawUpstreamQuery(source string) string {
	if source == "" {
		return ""
	}
	segments := strings.Split(source, "&")
	kept := make([]string, 0, len(segments))
	for _, segment := range segments {
		key := segment
		if separator := strings.IndexByte(key, '='); separator >= 0 {
			key = key[:separator]
		}
		if decoded, err := url.QueryUnescape(key); err == nil {
			key = decoded
		}
		if unsafeUpstreamQueryKey(key) {
			continue
		}
		kept = append(kept, segment)
	}
	return strings.Join(kept, "&")
}

func safeAttemptQuery(spec execution.AttemptSpec) string {
	if spec.RawQuery != "" {
		return safeRawUpstreamQuery(spec.RawQuery)
	}
	return safeUpstreamQuery(spec.Query).Encode()
}

func unsafeUpstreamQueryKey(key string) bool {
	normalized := strings.ReplaceAll(strings.ToLower(key), "-", "_")
	switch normalized {
	case "provider", "fallback", "fallbacks", "authorization", "proxy_authorization",
		"api_key", "apikey", "x_api_key", "x_goog_api_key", "key", "access_token":
		return true
	default:
		return false
	}
}

func normalizeListModelsV1Prefix(path string) (string, bool) {
	if !strings.HasSuffix(strings.ToLower(path), "/v1") {
		return path, false
	}
	version := path[len(path)-3:]
	for strings.HasSuffix(strings.ToLower(path[:len(path)-3]), "/v1") {
		path = path[:len(path)-3]
	}
	return path[:len(path)-3] + version, true
}

func resolveTypedTargetURL(baseURL, resourcePath, rawQuery string) (string, error) {
	parsed, err := url.Parse(baseURL)
	if err != nil || parsed == nil || !parsed.IsAbs() || parsed.Host == "" || parsed.User != nil || parsed.Fragment != "" {
		return "", fmt.Errorf("invalid target URL")
	}
	basePath := strings.TrimRight(parsed.Path, "/")
	if resourcePath == "/v1/models" {
		if normalized, versioned := normalizeListModelsV1Prefix(basePath); versioned {
			basePath, resourcePath = normalized, "/models"
		}
	}
	parsed.Path = basePath + resourcePath
	parsed.RawPath = ""
	if rawQuery != "" {
		parsed.RawQuery = rawQuery
	}
	return parsed.String(), nil
}

func resolveMultiProtocolGatewayTargetURL(baseURL, requestPath, rawQuery string) (string, error) {
	parsed, err := url.Parse(baseURL)
	if err != nil || parsed == nil || !parsed.IsAbs() || parsed.Host == "" || parsed.User != nil ||
		parsed.RawQuery != "" || parsed.ForceQuery || parsed.Fragment != "" ||
		!strings.HasPrefix(requestPath, "/") || strings.HasPrefix(requestPath, "//") {
		return "", fmt.Errorf("invalid multi-protocol gateway target URL")
	}
	target := strings.TrimRight(baseURL, "/") + requestPath
	if rawQuery != "" {
		target += "?" + rawQuery
	}
	return target, nil
}

func setTypedRequestURL(ctx *schemas.BifrostContext, requestURL string) {
	if ctx != nil && requestURL != "" {
		ctx.SetValue(schemas.BifrostContextKeyURLPath, requestURL)
	}
}

func safeUpstreamRequestHeader(canonical string) bool {
	switch canonical {
	case "Authorization", "Proxy-Authorization", "Api-Key", "X-Api-Key", "X-Goog-Api-Key",
		"Host", "Content-Length", "Connection", "Proxy-Connection", "Keep-Alive", "Te", "Trailer",
		"Transfer-Encoding", "Upgrade", "Cookie", "Set-Cookie":
		return false
	}
	return !strings.HasPrefix(strings.ToLower(canonical), "x-bf-")
}

func boundedRequestContext(parent context.Context, budget time.Duration) (context.Context, context.CancelFunc) {
	if parent == nil {
		parent = context.Background()
	}
	if budget > 0 {
		return context.WithTimeout(parent, budget)
	}
	if _, hasDeadline := parent.Deadline(); hasDeadline {
		return context.WithCancel(parent)
	}
	// Bifrost's fasthttp operation may outlive a canceled caller while it releases
	// pooled objects. A finite default keeps that SDK cleanup goroutine bounded.
	return context.WithTimeout(parent, defaultRequestBudget)
}

type responseGate struct {
	timer   *time.Timer
	fired   chan struct{}
	stopOne chan struct{}
}

func startPreResponseGate(cancel context.CancelFunc, timeouts execution.AttemptTimeouts) *responseGate {
	budget := timeouts.FirstByte
	gate := &responseGate{fired: make(chan struct{}), stopOne: make(chan struct{})}
	if budget <= 0 {
		return gate
	}
	// Core exposes neither an independent dial hook nor transport configuration
	// per attempt. This gate is therefore used only where the adapter can observe
	// a native response or complete client stream frame. Buffered converted unary
	// calls are bounded by Request instead of mislabeling body time as first byte.
	gate.timer = time.AfterFunc(budget, func() {
		select {
		case <-gate.stopOne:
			return
		default:
		}
		close(gate.fired)
		cancel()
	})
	return gate
}

func (g *responseGate) stop() {
	if g == nil {
		return
	}
	select {
	case <-g.stopOne:
		return
	default:
		close(g.stopOne)
	}
	if g.timer != nil {
		g.timer.Stop()
	}
}

func (g *responseGate) expired() bool {
	if g == nil {
		return false
	}
	select {
	case <-g.fired:
		return true
	default:
		return false
	}
}

func minimumPositive(values ...time.Duration) time.Duration {
	var result time.Duration
	for _, value := range values {
		if value > 0 && (result == 0 || value < result) {
			result = value
		}
	}
	return result
}

type streamIdleTimer struct {
	duration time.Duration
	timer    *time.Timer
	ch       <-chan time.Time
}

func newIdleTimer(duration time.Duration) *streamIdleTimer {
	timer := &streamIdleTimer{duration: duration}
	if duration > 0 {
		timer.timer = time.NewTimer(duration)
		timer.ch = timer.timer.C
	}
	return timer
}

func (t *streamIdleTimer) channel() <-chan time.Time {
	if t == nil {
		return nil
	}
	return t.ch
}

func (t *streamIdleTimer) pause() {
	if t == nil || t.timer == nil {
		return
	}
	if !t.timer.Stop() {
		select {
		case <-t.timer.C:
		default:
		}
	}
	t.ch = nil
}

func (t *streamIdleTimer) resume() {
	if t == nil || t.timer == nil {
		return
	}
	t.timer.Reset(t.duration)
	t.ch = t.timer.C
}

func (t *streamIdleTimer) stop() {
	if t != nil {
		t.pause()
	}
}

func safeValidationReason(err error) string {
	if err == nil {
		return "validation failed"
	}
	message := strings.TrimSpace(err.Error())
	if message == "" || strings.ContainsAny(message, "\r\n\x00") {
		return "validation failed"
	}
	if len(message) > 192 {
		return message[:192]
	}
	return message
}

func unaryContextFailure(ctx context.Context, preResponseExpired bool) execution.AttemptResult {
	kind, summary := contextFailure(ctx, preResponseExpired)
	return attemptedUnaryFailure(kind, summary)
}

func streamContextFailure(
	ctx context.Context,
	preResponseExpired bool,
	started bool,
	headers http.Header,
	requestID string,
	model string,
	usageEvidence *execution.UsageEvidence,
) execution.StreamResult {
	kind, summary := contextFailure(ctx, preResponseExpired)
	if !started {
		return attemptedStreamFailure(kind, summary)
	}
	return execution.StreamResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        http.StatusOK,
		Header:            headers.Clone(),
		Model:             model,
		UpstreamRequestID: requestID,
		Usage:             cloneUsage(usageEvidence),
		Error:             &execution.ErrorEvidence{Kind: kind, Summary: summary, RequestID: requestID},
	}
}

func contextFailure(ctx context.Context, preResponseExpired bool) (execution.ErrorKind, string) {
	if preResponseExpired || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return execution.ErrorKindTimeout, "upstream request timed out"
	}
	return execution.ErrorKindCanceled, "upstream request canceled"
}

func sdkStreamEndedNormally(ctx *schemas.BifrostContext) bool {
	if ctx == nil {
		return false
	}
	ended, _ := ctx.Value(schemas.BifrostContextKeyStreamEndIndicator).(bool)
	return ended
}

func terminatedStreamFailure(
	headers http.Header,
	requestID string,
	model string,
	usageEvidence *execution.UsageEvidence,
) execution.StreamResult {
	return execution.StreamResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        http.StatusOK,
		Header:            headers.Clone(),
		Model:             model,
		UpstreamRequestID: requestID,
		Usage:             cloneUsage(usageEvidence),
		Error: &execution.ErrorEvidence{
			Kind:      execution.ErrorKindTransport,
			Summary:   "upstream stream terminated before completion",
			RequestID: requestID,
		},
	}
}
