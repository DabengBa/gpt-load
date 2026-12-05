package bifrost

import (
	"fmt"
	"net/url"
	"strings"

	"gpt-load/internal/channel"
	"gpt-load/internal/protocol"
)

func convertedTypedTarget(
	providerKind channel.ProviderKind,
	baseURL string,
	model string,
	responses bool,
	stream bool,
	rawQuery string,
) (string, protocol.Protocol, error) {
	var resourcePath string
	var upstreamProtocol protocol.Protocol
	switch providerKind {
	case channel.ProviderOpenAI, channel.ProviderOpenAICompatible:
		resourcePath = "/chat/completions"
		upstreamProtocol = protocol.OpenAICompletions
		// Compatible targets are configured with Chat Completions only. Bifrost
		// translates a converted Responses request back to that operation; the
		// Responses path is reserved for native OpenAI targets.
		if responses && providerKind == channel.ProviderOpenAI {
			resourcePath = "/responses"
			upstreamProtocol = protocol.OpenAIResponses
		}
		if providerKind == channel.ProviderOpenAI {
			resourcePath = "/v1" + resourcePath
		}
	case channel.ProviderAnthropic:
		resourcePath = "/v1/messages"
		upstreamProtocol = protocol.Anthropic
	case channel.ProviderGemini:
		upstreamProtocol = protocol.Gemini
		action := "generateContent"
		if stream {
			action = "streamGenerateContent"
		}
		resourcePath = "/models/" + url.PathEscape(model) + ":" + action
		if stream {
			rawQuery = setRawQueryValue(rawQuery, "alt", "sse")
		}
	case channel.ProviderDeepSeek:
		resourcePath = "/chat/completions"
		upstreamProtocol = protocol.OpenAICompletions
	case channel.ProviderOpenRouter:
		resourcePath = "/v1/chat/completions"
		upstreamProtocol = protocol.OpenAICompletions
		if responses {
			resourcePath = "/v1/responses"
			upstreamProtocol = protocol.OpenAIResponses
		}
	case channel.ProviderGroq:
		if stream && rawQuery != "" {
			return "", "", fmt.Errorf("provider streaming query is not supported")
		}
		resourcePath = "/v1/chat/completions"
		upstreamProtocol = protocol.OpenAICompletions
	case channel.ProviderXAI:
		resourcePath = "/v1/chat/completions"
		upstreamProtocol = protocol.OpenAICompletions
		if responses {
			resourcePath = "/v1/responses"
			upstreamProtocol = protocol.OpenAIResponses
		} else if stream && rawQuery != "" {
			return "", "", fmt.Errorf("provider streaming query is not supported")
		}
	case channel.ProviderAzureOpenAI, channel.ProviderAWSBedrock, channel.ProviderGoogleVertex:
		if rawQuery != "" {
			return "", "", fmt.Errorf("provider-specific query is not supported")
		}
		return "", "", nil
	default:
		return "", "", fmt.Errorf("unsupported provider kind")
	}
	if baseURL != "" {
		target, err := resolveTypedTargetURL(baseURL, resourcePath, rawQuery)
		return target, upstreamProtocol, err
	}
	return appendTypedQuery(resourcePath, rawQuery), upstreamProtocol, nil
}

func deepSeekNativeTypedTarget(baseURL string, clientProtocol protocol.Protocol, rawQuery string) (string, protocol.Protocol, error) {
	resourcePath := ""
	upstreamProtocol := clientProtocol
	switch clientProtocol {
	case protocol.OpenAICompletions:
		resourcePath = "/chat/completions"
	case protocol.OpenAIResponses:
		resourcePath = "/responses"
	case protocol.Anthropic:
		resourcePath = "/anthropic/v1/messages"
	default:
		return "", "", fmt.Errorf("unsupported DeepSeek native protocol")
	}
	if baseURL != "" {
		target, err := resolveTypedTargetURL(baseURL, resourcePath, rawQuery)
		return target, upstreamProtocol, err
	}
	return appendTypedQuery(resourcePath, rawQuery), upstreamProtocol, nil
}

func convertedListModelsTarget(providerKind channel.ProviderKind, baseURL string, rawQuery string) (string, protocol.Protocol, error) {
	resourcePath := "/models"
	upstreamProtocol := protocol.OpenAICompletions
	switch providerKind {
	case channel.ProviderOpenAI:
		resourcePath = "/v1/models"
	case channel.ProviderAnthropic:
		resourcePath = "/v1/models"
		upstreamProtocol = protocol.Anthropic
	case channel.ProviderGemini:
		resourcePath = "/models"
		upstreamProtocol = protocol.Gemini
	case channel.ProviderDeepSeek:
		resourcePath = "/models"
	case channel.ProviderOpenRouter, channel.ProviderGroq, channel.ProviderXAI:
		resourcePath = "/v1/models"
	case channel.ProviderOpenAICompatible:
		if baseURL == "" {
			return "", "", fmt.Errorf("compatible target is required")
		}
		target, err := resolveTypedTargetURL(baseURL, resourcePath, rawQuery)
		return target, upstreamProtocol, err
	case channel.ProviderAzureOpenAI, channel.ProviderAWSBedrock, channel.ProviderGoogleVertex:
		if rawQuery != "" {
			return "", "", fmt.Errorf("provider-specific query is not supported")
		}
		return "", "", nil
	default:
		return "", "", fmt.Errorf("unsupported provider kind")
	}
	if baseURL != "" {
		target, err := resolveTypedTargetURL(baseURL, resourcePath, rawQuery)
		return target, upstreamProtocol, err
	}
	return appendTypedQuery(resourcePath, rawQuery), upstreamProtocol, nil
}

func appendTypedQuery(path, rawQuery string) string {
	if rawQuery == "" {
		return path
	}
	return path + "?" + rawQuery
}

func setRawQueryValue(source, key, value string) string {
	kept := removeRawQueryValue(source, key)
	if kept == "" {
		return url.QueryEscape(key) + "=" + url.QueryEscape(value)
	}
	return kept + "&" + url.QueryEscape(key) + "=" + url.QueryEscape(value)
}

func removeRawQueryValue(source, key string) string {
	segments := strings.Split(source, "&")
	kept := make([]string, 0, len(segments))
	for _, segment := range segments {
		rawKey := segment
		if separator := strings.IndexByte(rawKey, '='); separator >= 0 {
			rawKey = rawKey[:separator]
		}
		decodedKey, err := url.QueryUnescape(rawKey)
		if err == nil && strings.EqualFold(decodedKey, key) {
			continue
		}
		if source != "" || segment != "" {
			kept = append(kept, segment)
		}
	}
	return strings.Join(kept, "&")
}
