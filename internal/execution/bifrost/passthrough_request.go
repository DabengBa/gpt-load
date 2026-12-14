package bifrost

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/buger/jsonparser"
	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func nativeMessageProvider(providerKind channel.ProviderKind, spec execution.AttemptSpec) (schemas.ModelProvider, bool) {
	operation := spec.Operation
	// Match the request builder's wire operation without changing the outer probe.
	if providerKind == channel.ProviderOpenRouter && usesPreparedResponsesCreate(providerKind, spec) {
		operation = execution.OperationResponsesCreate
	}

	if spec.RouteMode != execution.RouteNative ||
		(operation != execution.OperationChatCompletion && operation != execution.OperationResponsesCreate) {
		return "", false
	}
	switch providerKind {
	case channel.ProviderDeepSeek, channel.ProviderOpenRouter, channel.ProviderGroq, channel.ProviderXAI:
		if spec.ClientProtocol == protocol.OpenAICompletions || spec.ClientProtocol == protocol.OpenAIResponses {
			return schemas.OpenAI, true
		}
		if providerKind == channel.ProviderDeepSeek && spec.ClientProtocol == protocol.Anthropic {
			return schemas.Anthropic, true
		}
	}
	return "", false
}

func sanitizeNativeChatBody(spec execution.AttemptSpec, stream ...bool) ([]byte, error) {
	return sanitizeNativeChatBodyWithUsage(spec, false, stream...)
}

func sanitizeNativeChatBodyWithUsage(spec execution.AttemptSpec, usage bool, stream ...bool) ([]byte, error) {
	if !usage && nativeUnchanged(spec.Body, spec.UpstreamModel, true, stream) {
		return spec.Body, nil
	}
	object, err := decodeNativeJSONObject(spec.Body)
	if err != nil {
		return nil, err
	}
	changed := stripNativeControlFields(object, spec.ChannelID == string(channel.OpenRouter))
	if !jsonStringEquals(object["model"], spec.UpstreamModel) {
		if err := forceJSONModel(object, spec.UpstreamModel); err != nil {
			return nil, err
		}
		changed = true
	}
	if len(stream) > 0 {
		_, exists := object["stream"]
		if (exists && !jsonBoolEquals(object["stream"], stream[0])) || (!exists && stream[0]) {
			object["stream"] = json.RawMessage(strconv.FormatBool(stream[0]))
			changed = true
		}
	}
	if usage {
		if err := setOpenAIStreamUsage(object); err != nil {
			return nil, err
		}
		changed = true
	}
	if !changed {
		return spec.Body, nil
	}
	return encodeNativeJSONObject(object)
}

func sanitizeNativeRequestBody(spec execution.AttemptSpec, stream bool) ([]byte, error) {
	switch {
	case spec.Operation == execution.OperationListModels:
		return nil, nil
	case (spec.ClientProtocol == protocol.OpenAICompletions || spec.ClientProtocol == protocol.Anthropic) &&
		spec.Operation == execution.OperationChatCompletion:
		return sanitizeNativeChatRequest(spec, stream)
	case spec.ClientProtocol == protocol.Anthropic && spec.Operation == execution.OperationCountTokens:
		return sanitizeNativeChatBody(spec)
	case spec.ClientProtocol == protocol.Gemini &&
		(spec.Operation == execution.OperationChatCompletion || spec.Operation == execution.OperationCountTokens):
		return sanitizeGeminiNativeRequest(spec.Body)
	case spec.ClientProtocol == protocol.OpenAIResponses &&
		spec.Operation == execution.OperationResponsesCreate:
		return sanitizeResponsesCreateRequest(spec, stream)
	case spec.ClientProtocol == protocol.OpenAIResponses &&
		(spec.Operation == execution.OperationResponsesCompact || spec.Operation == execution.OperationResponsesInputTokens):
		return sanitizeResponsesCompactRequest(spec)
	case spec.ClientProtocol == protocol.OpenAIResponses && spec.Operation == execution.OperationResponsesPassthrough:
		return sanitizeResponsesPassthroughRequest(spec)
	default:
		return sanitizeGenericNativeRequest(spec.Body)
	}
}

func sanitizeNativeChatRequest(spec execution.AttemptSpec, stream bool) ([]byte, error) {
	return sanitizeNativeChatBodyWithUsage(spec, spec.ClientProtocol == protocol.OpenAICompletions && stream && spec.IncludeUsage, stream)
}

func sanitizeGeminiNativeRequest(body []byte) ([]byte, error) {
	if nativeUnchanged(body, "", false, nil) {
		return body, nil
	}
	object, err := decodeNativeJSONObject(body)
	if err != nil {
		// Preserve malformed/opaque provider payloads for the upstream to
		// validate, while valid JSON is scrubbed below.
		return body, nil
	}
	if !stripNativeControlFields(object, false) {
		return body, nil
	}
	return encodeNativeJSONObject(object)
}

func sanitizeResponsesCreateRequest(spec execution.AttemptSpec, stream bool) ([]byte, error) {
	if nativeUnchanged(spec.Body, spec.UpstreamModel, true, []bool{stream}) {
		return spec.Body, nil
	}
	object, err := decodeNativeJSONObject(spec.Body)
	if err != nil {
		return nil, err
	}
	changed := stripNativeControlFields(object, spec.ChannelID == string(channel.OpenRouter))
	if !jsonStringEquals(object["model"], spec.UpstreamModel) {
		if err := forceJSONModel(object, spec.UpstreamModel); err != nil {
			return nil, err
		}
		changed = true
	}
	_, exists := object["stream"]
	if (exists && !jsonBoolEquals(object["stream"], stream)) || (!exists && stream) {
		object["stream"] = json.RawMessage(strconv.FormatBool(stream))
		changed = true
	}
	if !changed {
		return spec.Body, nil
	}
	return encodeNativeJSONObject(object)
}

func sanitizeResponsesCompactRequest(spec execution.AttemptSpec) ([]byte, error) {
	object, err := decodeNativeJSONObject(spec.Body)
	if err != nil {
		return nil, err
	}
	changed := stripNativeControlFields(object, false)
	if !jsonStringEquals(object["model"], spec.UpstreamModel) {
		if err := forceJSONModel(object, spec.UpstreamModel); err != nil {
			return nil, err
		}
		changed = true
	}
	if _, exists := object["stream"]; exists {
		delete(object, "stream")
		changed = true
	}
	if !changed {
		return spec.Body, nil
	}
	return encodeNativeJSONObject(object)
}

func sanitizeResponsesPassthroughRequest(spec execution.AttemptSpec) ([]byte, error) {
	if len(bytes.TrimSpace(spec.Body)) == 0 {
		return nil, nil
	}
	object, err := decodeNativeJSONObject(spec.Body)
	if err != nil {
		return nil, err
	}
	changed := stripNativeControlFields(object, false)
	if _, hasModel := object["model"]; hasModel && strings.TrimSpace(spec.UpstreamModel) != "" {
		if !jsonStringEquals(object["model"], spec.UpstreamModel) {
			if err := forceJSONModel(object, spec.UpstreamModel); err != nil {
				return nil, err
			}
			changed = true
		}
	}
	if !changed {
		return spec.Body, nil
	}
	return encodeNativeJSONObject(object)
}

func sanitizeGenericNativeRequest(body []byte) ([]byte, error) {
	if len(bytes.TrimSpace(body)) == 0 {
		return nil, nil
	}
	object, err := decodeNativeJSONObject(body)
	if err != nil {
		return nil, err
	}
	stripNativeControlFields(object, false)
	return encodeNativeJSONObject(object)
}

func sanitizeNativePassthroughRequest(
	spec execution.AttemptSpec,
	stream bool,
) ([]byte, http.Header, error) {
	if spec.ClientProtocol == protocol.OpenAIImages &&
		(spec.Operation == execution.OperationImagesGenerate || spec.Operation == execution.OperationImagesEdit) {
		request, err := dialect.NewOpenAIImages().SanitizeRequestForAttempt(&dialect.ParsedRequest{
			Method: spec.Method, Path: spec.Path, RawQuery: spec.RawQuery,
			Header: spec.Header.Clone(), Body: bytes.Clone(spec.Body),
		}, spec.UpstreamModel, stream)
		if err != nil {
			return nil, nil, err
		}
		return bytes.Clone(request.Body), request.Header.Clone(), nil
	}
	if spec.ClientProtocol == protocol.GeminiEmbeddings && spec.Operation == execution.OperationEmbeddingsCreate {
		request, err := dialect.NewGeminiEmbeddings().SanitizeRequestForAttempt(&dialect.ParsedRequest{
			Method: spec.Method, Path: spec.Path, RawQuery: spec.RawQuery,
			Header: spec.Header.Clone(), Body: spec.Body,
		}, spec.UpstreamModel)
		if err != nil {
			return nil, nil, err
		}
		return request.Body, request.Header, nil
	}
	body, err := sanitizeNativeRequestBody(spec, stream)
	if err != nil {
		return nil, nil, err
	}
	// An unchanged sanitizer result borrows the caller's body. The SDK may
	// read it after ExecuteStream returns (notably during cancellation), so
	// snapshot only that path; rewritten bodies already own their storage.
	if len(body) > 0 && len(spec.Body) > 0 && &body[0] == &spec.Body[0] {
		body = bytes.Clone(body)
	}
	return body, spec.Header.Clone(), nil
}

func decodeNativeJSONObject(body []byte) (map[string]json.RawMessage, error) {
	// Unmarshal reads the input directly instead of buffering a second full copy.
	// Keep the decoder fallback for its existing malformed/trailing error semantics.
	if json.Valid(body) {
		var object map[string]json.RawMessage
		if err := json.Unmarshal(body, &object); err != nil || object == nil {
			return nil, fmt.Errorf("decode request object")
		}
		return object, nil
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	var object map[string]json.RawMessage
	if err := decoder.Decode(&object); err != nil || object == nil {
		return nil, fmt.Errorf("decode request object")
	}
	var trailing json.RawMessage
	if err := decoder.Decode(&trailing); err != io.EOF {
		return nil, fmt.Errorf("request body has trailing data")
	}
	return object, nil
}

func stripNativeControlFields(object map[string]json.RawMessage, allowProviderPreferences bool) bool {
	changed := false
	for key, value := range object {
		// OpenRouter's native provider object selects its upstream providers.
		// Scalar gateway controls and case variants remain filtered.
		if allowProviderPreferences && key == "provider" && bytes.HasPrefix(bytes.TrimSpace(value), []byte("{")) {
			continue
		}
		normalized := strings.ReplaceAll(strings.ToLower(key), "-", "_")
		switch normalized {
		case "provider", "fallback", "fallbacks", "authorization", "proxy_authorization",
			"api_key", "apikey", "x_api_key", "x_goog_api_key":
			delete(object, key)
			changed = true
		}
	}
	return changed
}

func jsonStringEquals(raw json.RawMessage, expected string) bool {
	var value string
	return json.Unmarshal(raw, &value) == nil && value == expected
}

func jsonBoolEquals(raw json.RawMessage, expected bool) bool {
	var value bool
	return json.Unmarshal(raw, &value) == nil && value == expected
}

func includeOpenAIStreamUsage(body []byte) ([]byte, error) {
	object, err := decodeNativeJSONObject(body)
	if err != nil {
		return nil, err
	}
	if err := setOpenAIStreamUsage(object); err != nil {
		return nil, err
	}
	return encodeNativeJSONObject(object)
}

func setOpenAIStreamUsage(object map[string]json.RawMessage) error {
	options := make(map[string]json.RawMessage)
	if raw, exists := object["stream_options"]; exists &&
		!bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		if err := json.Unmarshal(raw, &options); err != nil || options == nil {
			return fmt.Errorf("stream_options must be an object or null")
		}
	}
	options["include_usage"] = json.RawMessage("true")
	encoded, err := json.Marshal(options)
	if err != nil {
		return fmt.Errorf("encode stream_options")
	}
	object["stream_options"] = encoded
	return nil
}

// nativeUnchanged is a conservative fast path: any gateway control or
// ambiguous escaped value falls back to the full decoder. Values are borrowed.
func nativeUnchanged(body []byte, model string, checkModel bool, stream []bool) bool {
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 || trimmed[0] != '{' || !json.Valid(trimmed) {
		return false
	}
	modelOK, streamOK, streamSeen, control := false, true, false, false
	err := jsonparser.ObjectEach(trimmed, func(key, value []byte, kind jsonparser.ValueType, _ int) error {
		switch strings.ReplaceAll(strings.ToLower(string(key)), "-", "_") {
		case "provider", "fallback", "fallbacks", "authorization", "proxy_authorization", "api_key", "apikey", "x_api_key", "x_goog_api_key":
			control = true
		}
		if string(key) == "model" && checkModel {
			modelOK = kind == jsonparser.String && !bytes.ContainsAny(value, `\`) && string(value) == model
		}
		if string(key) == "stream" && len(stream) > 0 {
			streamSeen = true
			streamOK = kind == jsonparser.Boolean && string(value) == strconv.FormatBool(stream[0])
		}
		return nil
	})
	return err == nil && !control && (!checkModel || modelOK) && (len(stream) == 0 || (streamOK && (streamSeen || !stream[0])))
}

func forceJSONModel(object map[string]json.RawMessage, upstreamModel string) error {
	model, err := json.Marshal(upstreamModel)
	if err != nil {
		return fmt.Errorf("encode selected model")
	}
	object["model"] = model
	return nil
}

func encodeNativeJSONObject(object map[string]json.RawMessage) ([]byte, error) {
	encoded, err := json.Marshal(object)
	if err != nil {
		return nil, fmt.Errorf("encode request object")
	}
	return encoded, nil
}
