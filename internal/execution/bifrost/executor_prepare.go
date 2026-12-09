package bifrost

import (
	"bytes"
	"net/http"
	"net/url"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

// prepare resolves and validates an attempt before any dispatch.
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
	if failure := validateModelTraceRoute(spec, resolved); failure != nil {
		return preparedAttempt{}, failure
	}
	if failure := validateProbeRoute(spec, resolved); failure != nil {
		return preparedAttempt{}, failure
	}
	return r.buildPreparedAttempt(spec, stream, resolved, channelID)
}

func validateModelTraceRoute(spec execution.AttemptSpec, resolved channel.ResolvedTarget) *execution.AttemptResult {
	if spec.Operation != execution.OperationModelTrace {
		return nil
	}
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
		return &failure
	}
	return nil
}

func validateProbeRoute(spec execution.AttemptSpec, resolved channel.ResolvedTarget) *execution.AttemptResult {
	if spec.Operation != execution.OperationProbe && spec.Operation != execution.OperationModelTrace {
		return nil
	}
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
		return &failure
	}
	return nil
}

// buildPreparedAttempt contains the ordered provider/credential/conversion gates.
func (r *Runtime) buildPreparedAttempt(
	spec execution.AttemptSpec,
	stream bool,
	resolved channel.ResolvedTarget,
	channelID channel.ID,
) (preparedAttempt, *execution.AttemptResult) {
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
	if usesPreparedResponsesCreate(providerKind, spec) {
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
		return r.prepareProbeAttempt(spec, resolved, provider, providerKind, mode, directKey, secrets, customTargetBaseURL, stream)
	}
	if spec.Operation == execution.OperationEmbeddingsCreate && spec.ClientProtocol == protocol.OpenAIEmbeddings && !convertedEmbeddings {
		return prepareEmbeddingsAttempt(spec, resolved, provider, providerKind, mode, convertedEmbeddings, safeQuery, directKey, secrets)
	}
	_, nativeMessagePassthrough := nativeMessageProvider(providerKind, spec)
	if convertedImages || convertedEmbeddings || mode == channel.RouteNative && (nativeMessagePassthrough || providerSupportsPassthrough(providerKind)) {
		return r.prepareNativePassthroughAttempt(spec, stream, resolved, provider, providerKind, mode, safeQuery, convertedImages, convertedEmbeddings, nativeMessagePassthrough, directKey, secrets)
	}
	return prepareConvertedAttempt(spec, stream, providerKind, mode, customTargetBaseURL, safeQuery, provider, directKey, secrets)
}

func usesPreparedResponsesCreate(providerKind channel.ProviderKind, spec execution.AttemptSpec) bool {
	return spec.Operation == execution.OperationProbe && spec.ClientProtocol == protocol.OpenAIResponses &&
		len(spec.ProbePreparedBody) > 0 && providerKind != channel.ProviderOpenAI && providerKind != channel.ProviderMultiProtocolGateway
}
