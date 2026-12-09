package modules

import (
	"gpt-load/internal/channel/spec"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func GeminiInteractions() spec.Module {
	return spec.Module{Definition: spec.Definition{
		ID: spec.GeminiInteractions, Name: "Google Gemini Interactions", Mark: "GI", Icon: "gemini",
		SearchTerms: []string{"google", "gemini"}, Description: "Google Gemini Interactions API",
		Connection:  spec.Connection{CredentialInput: "batch_text"},
		Params:      []spec.Field{{Key: "base_url", Label: "Base URL", InputKind: spec.InputURL, Normalizer: spec.NormalizeBaseURL}},
		Credentials: []spec.Field{{Key: "api_key", Label: "API Key", InputKind: spec.InputSecret, Required: true, Sensitive: true, Normalizer: spec.NormalizeNonEmpty}},
		Provider:    spec.ProviderBinding{ProviderKind: spec.ProviderGemini, CatalogProviderID: "google", EndpointPolicy: spec.EndpointSDKDefault, ProbeContract: spec.ProbeContract{Protocol: protocol.OpenAICompletions, MinOutputTokens: probeMinOutputTokens}},
		Routes: []spec.Route{
			spec.NewRoute(protocol.OpenAICompletions, execution.OperationChatCompletion, execution.RouteConverted),
			spec.NewRoute(protocol.OpenAICompletions, execution.OperationProbe, execution.RouteConverted),
			spec.NewResponsesCreateRoute(execution.RouteConverted, spec.ResponsesStoreHandlingUpstreamManaged),
			spec.NewRoute(protocol.OpenAIResponses, execution.OperationResponsesRetrieve, execution.RouteConverted),
			spec.NewRoute(protocol.OpenAIResponses, execution.OperationResponsesCancel, execution.RouteConverted),
			spec.NewRoute(protocol.OpenAIResponses, execution.OperationResponsesDelete, execution.RouteConverted),
			spec.NewRoute(protocol.GeminiInteractions, execution.OperationInteractionsCreate, execution.RouteNative),
			spec.NewRoute(protocol.GeminiInteractions, execution.OperationInteractionsGet, execution.RouteNative),
			spec.NewRoute(protocol.GeminiInteractions, execution.OperationInteractionsCancel, execution.RouteNative),
			spec.NewRoute(protocol.GeminiInteractions, execution.OperationInteractionsDelete, execution.RouteNative),
		},
	}}
}
