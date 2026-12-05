package dialect

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"unicode/utf8"
)

func inspectJSONRequestFields(body []byte, requireModel, responsesCreate bool) (RequestMetadata, error) {
	if !utf8.Valid(body) {
		return RequestMetadata{}, fmt.Errorf("request body must be valid UTF-8")
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	root, err := decoder.Token()
	if err != nil {
		return RequestMetadata{}, fmt.Errorf("decode request object: %w", err)
	}
	rootDelimiter, ok := root.(json.Delim)
	if !ok || rootDelimiter != '{' {
		return RequestMetadata{}, fmt.Errorf("request body must be a JSON object")
	}

	state := requestFieldState{}
	for decoder.More() {
		fieldToken, err := decoder.Token()
		if err != nil {
			return RequestMetadata{}, fmt.Errorf("decode request field: %w", err)
		}
		field, ok := fieldToken.(string)
		if !ok {
			return RequestMetadata{}, fmt.Errorf("request field name must be a string")
		}
		if err := state.applyField(decoder, field, responsesCreate); err != nil {
			return RequestMetadata{}, err
		}
	}

	end, err := decoder.Token()
	if err != nil {
		return RequestMetadata{}, fmt.Errorf("close request object: %w", err)
	}
	endDelimiter, ok := end.(json.Delim)
	if !ok || endDelimiter != '}' {
		return RequestMetadata{}, fmt.Errorf("request object is not closed")
	}
	var extra json.RawMessage
	if err := decoder.Decode(&extra); err != io.EOF {
		if err == nil {
			return RequestMetadata{}, fmt.Errorf("request body contains multiple JSON values")
		}
		return RequestMetadata{}, fmt.Errorf("decode request tail: %w", err)
	}
	if requireModel && !state.modelSeen {
		return RequestMetadata{}, fmt.Errorf("model is required")
	}
	return state.result, nil
}

type requestFieldState struct {
	result               RequestMetadata
	modelSeen            bool
	streamSeen           bool
	previousResponseSeen bool
	promptCacheKeySeen   bool
}

func (state *requestFieldState) applyField(decoder *json.Decoder, field string, responsesCreate bool) error {
	switch {
	case strings.EqualFold(field, "model"):
		if field != "model" || state.modelSeen {
			return fmt.Errorf("model field must be unique lowercase model")
		}
		state.modelSeen = true
		value, err := decoder.Token()
		if err != nil {
			return fmt.Errorf("decode model: %w", err)
		}
		model, valid := value.(string)
		if !valid {
			return fmt.Errorf("model must be a string")
		}
		if model == "" || strings.TrimSpace(model) != model {
			return fmt.Errorf(
				"model must be non-empty without boundary whitespace",
			)
		}
		state.result.Model = &model
	case strings.EqualFold(field, "stream"):
		if field != "stream" || state.streamSeen {
			return fmt.Errorf("stream field must be unique lowercase stream")
		}
		state.streamSeen = true
		value, err := decoder.Token()
		if err != nil {
			return fmt.Errorf("decode stream: %w", err)
		}
		var valid bool
		state.result.Stream, valid = value.(bool)
		if !valid {
			return fmt.Errorf("stream must be a boolean")
		}
	case responsesCreate && field == "prompt_cache_key":
		if state.promptCacheKeySeen {
			return fmt.Errorf("prompt_cache_key must be unique")
		}
		state.promptCacheKeySeen = true
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return fmt.Errorf("decode prompt_cache_key: %w", err)
		}
		var value string
		if json.Unmarshal(raw, &value) == nil && validPromptCacheKey(value) {
			state.result.PromptCacheKey = value
		}
	case responsesCreate && field == "previous_response_id":
		if state.previousResponseSeen {
			return fmt.Errorf("previous_response_id must be unique")
		}
		state.previousResponseSeen = true
		if err := decoder.Decode(&state.result.PreviousResponseID); err != nil {
			return fmt.Errorf("previous_response_id must be a string or null")
		}
	default:
		var ignored json.RawMessage
		if err := decoder.Decode(&ignored); err != nil {
			return fmt.Errorf("decode request field %q: %w", field, err)
		}
	}
	return nil
}
