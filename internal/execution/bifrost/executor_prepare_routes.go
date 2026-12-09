package bifrost

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"strings"

	"github.com/tidwall/gjson"

	"github.com/maximhq/bifrost/core/providers/gemini"
	"github.com/maximhq/bifrost/core/providers/openai"
	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/execution/geminiembedding"
	"gpt-load/internal/execution/geminiimage"
	"gpt-load/internal/protocol"
)

func (r *Runtime) prepareProbeAttempt(
	spec execution.AttemptSpec,
	resolved channel.ResolvedTarget,
	provider schemas.ModelProvider,
	providerKind channel.ProviderKind,
	mode channel.RouteMode,
	directKey schemas.Key,
	secrets []string,
	customTargetBaseURL string,
	stream bool,
) (preparedAttempt, *execution.AttemptResult) {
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
		if isInteractionsModelTrace(spec) {
			responsesRequest := request.ToResponsesRequest()
			responsesRequest.Params.Store = schemas.Ptr(false)
			return preparedAttempt{
				provider: provider, mode: mode, upstreamProtocol: protocol.GeminiInteractions,
				responsesRequest: responsesRequest, typedURL: interactionsPathContext,
				clientProtocol: spec.ClientProtocol, directKey: directKey, secrets: secrets,
			}, nil
		}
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
	return preparedAttempt{}, nil
}

func prepareEmbeddingsAttempt(
	spec execution.AttemptSpec,
	resolved channel.ResolvedTarget,
	provider schemas.ModelProvider,
	providerKind channel.ProviderKind,
	mode channel.RouteMode,
	convertedEmbeddings bool,
	safeQuery string,
	directKey schemas.Key,
	secrets []string,
) (preparedAttempt, *execution.AttemptResult) {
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
	return preparedAttempt{}, nil
}

func (r *Runtime) prepareNativePassthroughAttempt(
	spec execution.AttemptSpec,
	stream bool,
	resolved channel.ResolvedTarget,
	provider schemas.ModelProvider,
	providerKind channel.ProviderKind,
	mode channel.RouteMode,
	safeQuery string,
	convertedImages bool,
	convertedEmbeddings bool,
	nativeMessagePassthrough bool,
	directKey schemas.Key,
	secrets []string,
) (preparedAttempt, *execution.AttemptResult) {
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
		if err == nil && spec.ClientProtocol == protocol.GeminiInteractions && spec.Operation == execution.OperationInteractionsCreate && spec.ClientModel != spec.UpstreamModel {
			body, err = rewriteInteractionsCreateModel(body, spec.UpstreamModel)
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
	return preparedAttempt{}, nil
}

func prepareConvertedAttempt(
	spec execution.AttemptSpec,
	stream bool,
	providerKind channel.ProviderKind,
	mode channel.RouteMode,
	customTargetBaseURL string,
	safeQuery string,
	provider schemas.ModelProvider,
	directKey schemas.Key,
	secrets []string,
) (preparedAttempt, *execution.AttemptResult) {
	interactionsConverted := spec.ChannelID == string(channel.GeminiInteractions) && spec.ClientProtocol != protocol.GeminiInteractions &&
		(spec.Operation == execution.OperationResponsesCreate || spec.Operation == execution.OperationChatCompletion ||
			isResponsesLifecycle(spec.Operation))
	if interactionsConverted {
		if spec.Operation == execution.OperationChatCompletion {
			var openAIRequest openai.OpenAIChatRequest
			if err := json.Unmarshal(spec.Body, &openAIRequest); err != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "invalid OpenAI chat request body")
				return preparedAttempt{}, &failure
			}
			conversionContext := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
			chatRequest := openAIRequest.ToBifrostChatRequest(conversionContext)
			conversionContext.Cancel()
			if chatRequest == nil || chatRequest.Input == nil {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, "OpenAI chat messages are required")
				return preparedAttempt{}, &failure
			}
			request := chatRequest.ToResponsesRequest()
			request.Provider = provider
			request.Model = spec.UpstreamModel
			request.Fallbacks = nil
			request.RawRequestBody = nil
			if request.Params == nil {
				request.Params = &schemas.ResponsesParameters{}
			}
			if err := mergeConvertedParameterOverrides(spec, &request.Params.ExtraParams); err != nil {
				failure := notSentUnaryFailure(execution.ErrorKindInvalidRequest, err.Error())
				return preparedAttempt{}, &failure
			}
			if hasResponsesContinuationToken(request.Params) {
				failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, "continuation_token cannot be replayed through converted Interactions")
				return preparedAttempt{}, &failure
			}
			stripResponsesControlParams(request.Params)
			return preparedAttempt{
				provider: provider, mode: mode, upstreamProtocol: protocol.OpenAIResponses,
				responsesRequest: request, typedURL: interactionsPathContext,
				clientProtocol: spec.ClientProtocol, directKey: directKey, secrets: secrets,
			}, nil
		}
		if isResponsesLifecycle(spec.Operation) {
			prepared := buildConvertedResponsesLifecycle(spec, provider)
			prepared.provider, prepared.mode = provider, mode
			prepared.upstreamProtocol = protocol.OpenAIResponses
			prepared.typedURL = interactionsPathContext
			prepared.clientProtocol = spec.ClientProtocol
			prepared.directKey, prepared.secrets = directKey, secrets
			return prepared, nil
		}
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
		return finishConvertedPreparation(spec, providerKind, preparedAttempt{
			provider: provider, mode: mode, upstreamProtocol: protocol.OpenAIResponses,
			responsesRequest: request, typedURL: interactionsPathContext,
			clientProtocol: spec.ClientProtocol, directKey: directKey, secrets: secrets,
		})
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
