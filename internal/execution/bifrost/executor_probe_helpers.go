package bifrost

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/maximhq/bifrost/core/providers/anthropic"
	"github.com/maximhq/bifrost/core/providers/gemini"
	providerutils "github.com/maximhq/bifrost/core/providers/utils"
	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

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
	if listModelsRequestShape(spec, stream) || probeRequestShape(spec, stream) {
		return true
	}
	return protocolRequestShape(spec, stream)
}

func listModelsRequestShape(spec execution.AttemptSpec, stream bool) bool {
	if spec.Operation != execution.OperationListModels {
		return false
	}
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

func probeRequestShape(spec execution.AttemptSpec, stream bool) bool {
	if spec.Operation != execution.OperationProbe && spec.Operation != execution.OperationModelTrace {
		return false
	}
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

func protocolRequestShape(spec execution.AttemptSpec, stream bool) bool {
	switch spec.ClientProtocol {
	case protocol.GeminiInteractions:
		return interactionsRequestShape(spec, stream)
	case protocol.OpenAICompletions:
		return spec.Operation == execution.OperationChatCompletion &&
			spec.Method == http.MethodPost && spec.Path == openAIChatPath
	case protocol.OpenAIResponses:
		return responsesRequestShape(spec, stream)
	case protocol.OpenAIImages:
		return imagesRequestShape(spec, stream)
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
		return geminiRequestShape(spec, stream)
	}
	return false
}

func interactionsRequestShape(spec execution.AttemptSpec, stream bool) bool {
	if spec.RouteMode != execution.RouteNative {
		return false
	}
	switch spec.Operation {
	case execution.OperationInteractionsCreate:
		return !stream && spec.Method == http.MethodPost && spec.Path == "/v1beta/interactions"
	case execution.OperationInteractionsGet:
		return spec.Method == http.MethodGet && validInteractionsResourcePath(spec.Path, "")
	case execution.OperationInteractionsCancel:
		return !stream && spec.Method == http.MethodPost && validInteractionsResourcePath(spec.Path, "cancel")
	case execution.OperationInteractionsDelete:
		return !stream && spec.Method == http.MethodDelete && validInteractionsResourcePath(spec.Path, "")
	}
	return false
}

func validInteractionsResourcePath(path, action string) bool {
	remainder, ok := strings.CutPrefix(path, "/v1beta/interactions/")
	if !ok || remainder == "" {
		return false
	}
	parts := strings.Split(remainder, "/")
	if action == "" {
		return len(parts) == 1 && validResourceID(parts[0])
	}
	return len(parts) == 2 && validResourceID(parts[0]) && parts[1] == action
}

func responsesRequestShape(spec execution.AttemptSpec, stream bool) bool {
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
	return false
}

func imagesRequestShape(spec execution.AttemptSpec, stream bool) bool {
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
}

func geminiRequestShape(spec execution.AttemptSpec, stream bool) bool {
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
	if spec.ClientProtocol == protocol.GeminiInteractions {
		return spec.Path, nil
	}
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
			return schemas.Key{}, nil, probeCredentialError("Bedrock region is required")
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
			return schemas.Key{}, nil, probeCredentialError("Vertex location is invalid")
		}
		if target.Location == "" {
			target.Location = "global"
		}
		serviceAccount, ok := credential.Value("service_account_json")
		if !ok || serviceAccount == "" {
			return schemas.Key{}, nil, probeCredentialError("Vertex service account is required")
		}
		var account struct {
			ProjectID string `json:"project_id"`
		}
		if json.Unmarshal([]byte(serviceAccount), &account) != nil || strings.TrimSpace(account.ProjectID) == "" {
			return schemas.Key{}, nil, probeCredentialError("Vertex service account project is required")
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

type probeCredentialError string

func (err probeCredentialError) Error() string { return string(err) }
