package bifrost

import (
	"fmt"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

// ValidateRouteCapability reports whether the Bifrost-backed implementation
// can execute one fixed route shape. Channel modules choose a subset of this
// implementation bound; this method does not make product routing decisions.
func (manager *RuntimeManager) ValidateRouteCapability(
	providerKind channel.ProviderKind,
	route channel.RouteDescriptor,
) error {
	if manager == nil {
		return fmt.Errorf("runtime manager is unavailable")
	}
	if _, sdkBacked := sdkProviderSpecFor(providerKind); !sdkBacked &&
		providerKind != channel.ProviderOpenAICompatible && providerKind != channel.ProviderMultiProtocolGateway {
		return fmt.Errorf("provider is not implemented by Bifrost")
	}
	if route.RouteMode == execution.RouteConverted {
		if convertedRouteImplemented(providerKind, route.ClientProtocol, route.Operation) {
			return nil
		}
		if providerKind == channel.ProviderGemini &&
			(route.ClientProtocol == protocol.OpenAIResponses || route.ClientProtocol == protocol.OpenAICompletions) &&
			isResponsesLifecycle(route.Operation) {
			return nil
		}
		return fmt.Errorf("converted route is not implemented")
	}
	if route.RouteMode != execution.RouteNative || !nativeRouteImplemented(providerKind, route.ClientProtocol, route.Operation) {
		return fmt.Errorf("native route is not implemented")
	}
	return nil
}

// isGeneratedTextDiagnostic reports the operations that share one generated-text
// route shape: protocol probes and ModelTrace fingerprint challenges. They are
// the same wire path, so the route tables must stay in sync.
func isGeneratedTextDiagnostic(operation execution.Operation) bool {
	return operation == execution.OperationProbe || operation == execution.OperationModelTrace
}

func convertedRouteImplemented(providerKind channel.ProviderKind, clientProtocol protocol.Protocol, operation execution.Operation) bool {
	switch operation {
	case execution.OperationEmbeddingsCreate:
		return providerKind == channel.ProviderGemini && clientProtocol == protocol.OpenAIEmbeddings
	case execution.OperationImagesGenerate:
		return providerKind == channel.ProviderGemini && clientProtocol == protocol.OpenAIImages
	case execution.OperationListModels:
		return clientProtocol != protocol.OpenAIResponses && clientProtocol != protocol.Rerank && clientProtocol.Valid()
	case execution.OperationProbe:
		return clientProtocol.SupportsGeneratedText()
	case execution.OperationModelTrace:
		// A fingerprint challenge is wire-identical to a probe, but it stays a
		// separate operation so route tables and validators cannot drift silently.
		return clientProtocol.SupportsGeneratedText()
	case execution.OperationChatCompletion:
		return clientProtocol == protocol.OpenAICompletions ||
			clientProtocol == protocol.Anthropic ||
			clientProtocol == protocol.Gemini
	case execution.OperationResponsesCreate:
		return clientProtocol == protocol.OpenAIResponses
	case execution.OperationResponsesInputTokens:
		return clientProtocol == protocol.OpenAIResponses
	case execution.OperationCountTokens:
		return clientProtocol == protocol.Anthropic || clientProtocol == protocol.Gemini
	default:
		return false
	}
}

func nativeRouteImplemented(
	providerKind channel.ProviderKind,
	clientProtocol protocol.Protocol,
	operation execution.Operation,
) bool {
	if clientProtocol == protocol.Rerank {
		return (providerKind == channel.ProviderOpenAICompatible || providerKind == channel.ProviderMultiProtocolGateway) &&
			(operation == execution.OperationRerank || isGeneratedTextDiagnostic(operation))
	}
	switch providerKind {
	case channel.ProviderOpenAI:
		if clientProtocol == protocol.OpenAIEmbeddings {
			return operation == execution.OperationEmbeddingsCreate
		}
		if clientProtocol == protocol.OpenAIImages {
			return operation == execution.OperationImagesGenerate || operation == execution.OperationImagesEdit
		}
		return nativeOpenAIProtocolOperation(clientProtocol, operation, true)
	case channel.ProviderAnthropic:
		return clientProtocol == protocol.Anthropic && standardProtocolOperation(clientProtocol, operation)
	case channel.ProviderGemini:
		if clientProtocol == protocol.GeminiEmbeddings {
			return operation == execution.OperationEmbeddingsCreate || isGeneratedTextDiagnostic(operation)
		}
		if clientProtocol == protocol.GeminiInteractions {
			return operation == execution.OperationInteractionsCreate ||
				operation == execution.OperationInteractionsGet ||
				operation == execution.OperationInteractionsCancel ||
				operation == execution.OperationInteractionsDelete
		}
		return clientProtocol == protocol.Gemini && standardProtocolOperation(clientProtocol, operation)
	case channel.ProviderMultiProtocolGateway:
		switch clientProtocol {
		case protocol.OpenAICompletions:
			return operation == execution.OperationChatCompletion ||
				operation == execution.OperationListModels ||
				isGeneratedTextDiagnostic(operation)
		case protocol.OpenAIResponses:
			return operation == execution.OperationResponsesCreate ||
				isGeneratedTextDiagnostic(operation) ||
				nativeResponsesLifecycleOperation(operation)
		case protocol.OpenAIImages:
			return operation == execution.OperationImagesGenerate ||
				operation == execution.OperationImagesEdit
		case protocol.OpenAIEmbeddings:
			return operation == execution.OperationEmbeddingsCreate
		case protocol.GeminiEmbeddings:
			return operation == execution.OperationEmbeddingsCreate || isGeneratedTextDiagnostic(operation)
		case protocol.Anthropic, protocol.Gemini:
			return operation == execution.OperationChatCompletion ||
				isGeneratedTextDiagnostic(operation) ||
				operation == execution.OperationCountTokens ||
				operation == execution.OperationListModels
		default:
			return false
		}
	case channel.ProviderOpenAICompatible:
		if clientProtocol == protocol.OpenAIEmbeddings {
			return operation == execution.OperationEmbeddingsCreate
		}
		if clientProtocol == protocol.OpenAIImages {
			return operation == execution.OperationImagesGenerate || operation == execution.OperationImagesEdit
		}
		return clientProtocol == protocol.OpenAICompletions && standardProtocolOperation(clientProtocol, operation)
	case channel.ProviderDeepSeek:
		switch clientProtocol {
		case protocol.OpenAICompletions, protocol.OpenAIResponses:
			return standardProtocolOperation(clientProtocol, operation)
		case protocol.Anthropic:
			return operation == execution.OperationChatCompletion || isGeneratedTextDiagnostic(operation)
		default:
			return false
		}
	case channel.ProviderOpenRouter:
		if clientProtocol == protocol.OpenAIEmbeddings {
			return operation == execution.OperationEmbeddingsCreate
		}
		return nativeOpenAIProtocolOperation(clientProtocol, operation, false)
	case channel.ProviderXAI:
		return nativeOpenAIProtocolOperation(clientProtocol, operation, false)
	case channel.ProviderGroq:
		return clientProtocol == protocol.OpenAICompletions && standardProtocolOperation(clientProtocol, operation)
	case channel.ProviderGoogleVertex:
		return clientProtocol == protocol.Gemini &&
			(operation == execution.OperationChatCompletion || isGeneratedTextDiagnostic(operation))
	default:
		return false
	}
}

func nativeOpenAIProtocolOperation(
	clientProtocol protocol.Protocol,
	operation execution.Operation,
	responsesLifecycle bool,
) bool {
	if standardProtocolOperation(clientProtocol, operation) {
		return clientProtocol == protocol.OpenAICompletions || clientProtocol == protocol.OpenAIResponses
	}
	return responsesLifecycle && clientProtocol == protocol.OpenAIResponses && nativeResponsesLifecycleOperation(operation)
}

func nativeResponsesLifecycleOperation(operation execution.Operation) bool {
	switch operation {
	case execution.OperationResponsesRetrieve,
		execution.OperationResponsesDelete,
		execution.OperationResponsesCancel,
		execution.OperationResponsesInputItems,
		execution.OperationResponsesCompact,
		execution.OperationResponsesInputTokens,
		execution.OperationResponsesPassthrough:
		return true
	default:
		return false
	}
}

func standardProtocolOperation(clientProtocol protocol.Protocol, operation execution.Operation) bool {
	switch clientProtocol {
	case protocol.OpenAICompletions, protocol.Anthropic, protocol.Gemini:
		return operation == execution.OperationChatCompletion ||
			((clientProtocol == protocol.Anthropic || clientProtocol == protocol.Gemini) && operation == execution.OperationCountTokens) ||
			operation == execution.OperationListModels ||
			isGeneratedTextDiagnostic(operation)
	case protocol.OpenAIResponses:
		return operation == execution.OperationResponsesCreate ||
			isGeneratedTextDiagnostic(operation)
	default:
		return false
	}
}
