package dialect

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"unicode/utf8"

	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

const geminiInteractionsPath = "/v1beta/interactions"

type GeminiInteractions struct{}

var _ Dialect = (*GeminiInteractions)(nil)

func NewGeminiInteractions() *GeminiInteractions {
	return &GeminiInteractions{}
}

func (*GeminiInteractions) Protocol() protocol.Protocol {
	return protocol.GeminiInteractions
}

func (d *GeminiInteractions) InspectRequest(req *ParsedRequest) (RequestMetadata, error) {
	if req == nil {
		return RequestMetadata{}, fmt.Errorf("parsed request is required")
	}
	if req.Method == http.MethodPost && req.Path == geminiInteractionsPath {
		return d.inspectCreate(req)
	}
	metadata, err := d.inspectResource(req)
	if err != nil {
		return RequestMetadata{}, err
	}
	if req.Method == http.MethodGet {
		stream, present, err := inspectInteractionsStreamQuery(req.RawQuery)
		if err != nil {
			return RequestMetadata{}, err
		}
		if present {
			metadata.Stream = stream
		}
	}
	return metadata, nil
}

func (d *GeminiInteractions) inspectCreate(req *ParsedRequest) (RequestMetadata, error) {
	fields, err := inspectGeminiInteractionsFields(req.Body)
	metadata := RequestMetadata{}
	if err != nil {
		return RequestMetadata{}, fmt.Errorf("decode %s request: %w", d.Protocol(), err)
	}
	if fields.continuationTokenSeen {
		return RequestMetadata{}, fmt.Errorf("continuation_token is not supported by %s", d.Protocol())
	}
	if fields.modelSeen == fields.agentSeen {
		return RequestMetadata{}, fmt.Errorf("exactly one of model or agent is required")
	}
	if fields.modelSeen {
		metadata.Model = fields.model
	} else {
		metadata.Model = fields.agent
	}
	metadata.Stream = fields.stream
	metadata.PreviousResponseID = fields.previousInteractionID
	metadata.Operation = execution.OperationInteractionsCreate
	metadata.RouteRequirement = execution.RouteRequirementAny
	metadata.ResponsesStorePreference = execution.ResponsesStorePreferencePreferStored
	if fields.storeSeen {
		if !fields.storeValid {
			metadata.RouteRequirement = execution.RouteRequirementNative
			metadata.ResponsesStorePreference = execution.ResponsesStorePreferenceNone
		} else if !fields.store {
			metadata.ResponsesStorePreference = execution.ResponsesStorePreferenceNone
		}
	}
	if fields.background {
		metadata.RouteRequirement = execution.RouteRequirementNative
	}
	if fields.previousInteractionID != "" || fields.agentSeen {
		metadata.RouteRequirement = execution.RouteRequirementNative
		metadata.ResponsesStorePreference = execution.ResponsesStorePreferenceRequireStored
	}
	metadata.ObserveUsage = true
	return metadata, nil
}

func (d *GeminiInteractions) inspectResource(req *ParsedRequest) (RequestMetadata, error) {
	resourcePath, found := strings.CutPrefix(req.Path, geminiInteractionsPath+"/")
	if !found || resourcePath == "" {
		return RequestMetadata{}, fmt.Errorf("invalid %s resource path", d.Protocol())
	}
	resourceID, suffix, _ := strings.Cut(resourcePath, "/")
	if resourceID == "" || strings.Contains(resourceID, "/") || strings.TrimSpace(resourceID) != resourceID {
		return RequestMetadata{}, fmt.Errorf("invalid %s resource ID", d.Protocol())
	}
	var operation execution.Operation
	switch {
	case suffix == "" && req.Method == http.MethodGet:
		operation = execution.OperationInteractionsGet
	case suffix == "" && req.Method == http.MethodDelete:
		operation = execution.OperationInteractionsDelete
	case suffix == "cancel" && req.Method == http.MethodPost:
		operation = execution.OperationInteractionsCancel
	default:
		return RequestMetadata{}, fmt.Errorf("unsupported %s resource operation", d.Protocol())
	}
	return RequestMetadata{
		Operation:          operation,
		RouteRequirement:   execution.RouteRequirementNative,
		ResponseResourceID: resourceID,
	}, nil
}

// RejectGeminiInteractionsContinuationToken rejects a create body whose
// continuation_token can resume provider-side state outside the binding check.
// It is intentionally independent from InspectRequest so callers that modify
// the body (for example parameter overrides) can re-check the effective body.
func RejectGeminiInteractionsContinuationToken(body []byte) error {
	return inspectJSONFieldsWithHandler(body, func(decoder *json.Decoder, field string) error {
		if strings.EqualFold(field, "continuation_token") {
			var ignored json.RawMessage
			if err := decoder.Decode(&ignored); err != nil {
				return fmt.Errorf("decode continuation_token: %w", err)
			}
			return fmt.Errorf("continuation_token is not supported by %s", protocol.GeminiInteractions)
		}
		var ignored json.RawMessage
		if err := decoder.Decode(&ignored); err != nil {
			return fmt.Errorf("decode request field %q: %w", field, err)
		}
		return nil
	})
}

func inspectInteractionsStreamQuery(rawQuery string) (bool, bool, error) {
	values, err := url.ParseQuery(rawQuery)
	if err != nil {
		return false, false, fmt.Errorf("decode %s query: %w", protocol.GeminiInteractions, err)
	}
	streamValues, exists := values["stream"]
	if !exists {
		return false, false, nil
	}
	if len(streamValues) != 1 {
		return false, false, fmt.Errorf("stream query parameter must be unique")
	}
	switch streamValues[0] {
	case "true":
		return true, true, nil
	case "false":
		return false, true, nil
	default:
		return false, false, fmt.Errorf("stream query parameter must be true or false")
	}
}

type geminiInteractionsFields struct {
	model                 *string
	modelSeen             bool
	agent                 *string
	agentSeen             bool
	stream                bool
	store                 bool
	storeSeen             bool
	storeValid            bool
	previousInteractionID string
	previousIDSeen        bool
	continuationTokenSeen bool
	background            bool
}

func inspectGeminiInteractionsFields(body []byte) (geminiInteractionsFields, error) {
	state := geminiInteractionsFields{storeValid: true}
	err := inspectJSONFieldsWithHandler(body, state.applyField)
	return state, err
}

func (state *geminiInteractionsFields) applyField(decoder *json.Decoder, field string) error {
	switch {
	case strings.EqualFold(field, "model"):
		return state.decodeUniqueLowerString(decoder, field, "model", &state.modelSeen, &state.model)
	case strings.EqualFold(field, "agent"):
		return state.decodeUniqueLowerString(decoder, field, "agent", &state.agentSeen, &state.agent)
	case strings.EqualFold(field, "stream"):
		if field != "stream" {
			return fmt.Errorf("stream field must be unique lowercase stream")
		}
		value, err := decodeBool(decoder, "stream")
		if err != nil {
			return err
		}
		state.stream = value
		return nil
	case strings.EqualFold(field, "store"):
		return state.decodeStoreField(decoder, field)
	case field == "previous_interaction_id":
		return state.decodePreviousInteractionID(decoder)
	case field == "continuation_token":
		if state.continuationTokenSeen {
			return fmt.Errorf("continuation_token must be unique")
		}
		state.continuationTokenSeen = true
		var ignored json.RawMessage
		if err := decoder.Decode(&ignored); err != nil {
			return fmt.Errorf("decode continuation_token: %w", err)
		}
		return nil
	case strings.EqualFold(field, "background"):
		if field != "background" {
			return fmt.Errorf("background field must be unique lowercase background")
		}
		value, err := decodeBool(decoder, "background")
		if err != nil {
			return err
		}
		state.background = value
		return nil
	default:
		if normalizeInteractionsFieldName(field) == "overrides" {
			return fmt.Errorf("parameter overrides are not allowed for %s", protocol.GeminiInteractions)
		}
		var ignored json.RawMessage
		if err := decoder.Decode(&ignored); err != nil {
			return fmt.Errorf("decode request field %q: %w", field, err)
		}
		return nil
	}
}

func (state *geminiInteractionsFields) decodeUniqueLowerString(
	decoder *json.Decoder, field, targetName string, seen *bool, target **string,
) error {
	if field != targetName {
		return fmt.Errorf("%s field must be unique lowercase %s", targetName, targetName)
	}
	if *seen {
		return fmt.Errorf("%s must be unique", targetName)
	}
	*seen = true
	value, err := decodeNonEmptyString(decoder, targetName)
	if err != nil {
		return err
	}
	*target = &value
	return nil
}

func (state *geminiInteractionsFields) decodeStoreField(decoder *json.Decoder, field string) error {
	if field != "store" {
		return fmt.Errorf("store field must be unique lowercase store")
	}
	if state.storeSeen {
		return fmt.Errorf("store must be unique")
	}
	state.storeSeen = true
	value, err := decoder.Token()
	if err != nil {
		return fmt.Errorf("decode store: %w", err)
	}
	if value == nil {
		state.storeValid = false
		return nil
	}
	boolValue, valid := value.(bool)
	if !valid {
		return fmt.Errorf("store must be a boolean")
	}
	state.store = boolValue
	return nil
}

func (state *geminiInteractionsFields) decodePreviousInteractionID(decoder *json.Decoder) error {
	if state.previousIDSeen {
		return fmt.Errorf("previous_interaction_id must be unique")
	}
	state.previousIDSeen = true
	var raw json.RawMessage
	if err := decoder.Decode(&raw); err != nil {
		return fmt.Errorf("decode previous_interaction_id: %w", err)
	}
	if err := json.Unmarshal(raw, &state.previousInteractionID); err != nil {
		return fmt.Errorf("previous_interaction_id must be a string or null")
	}
	return nil
}

func normalizeInteractionsFieldName(field string) string {
	field = strings.ToLower(field)
	field = strings.ReplaceAll(field, "_", "")
	return strings.ReplaceAll(field, "-", "")
}

func inspectJSONFieldsWithHandler(body []byte, apply func(*json.Decoder, string) error) error {
	if !utf8.Valid(body) {
		return fmt.Errorf("request body must be valid UTF-8")
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	root, err := decoder.Token()
	if err != nil {
		return fmt.Errorf("decode request object: %w", err)
	}
	rootDelimiter, ok := root.(json.Delim)
	if !ok || rootDelimiter != '{' {
		return fmt.Errorf("request body must be a JSON object")
	}
	for decoder.More() {
		fieldToken, err := decoder.Token()
		if err != nil {
			return fmt.Errorf("decode request field: %w", err)
		}
		field, ok := fieldToken.(string)
		if !ok {
			return fmt.Errorf("request field name must be a string")
		}
		if err := apply(decoder, field); err != nil {
			return err
		}
	}
	end, err := decoder.Token()
	if err != nil {
		return fmt.Errorf("close request object: %w", err)
	}
	endDelimiter, ok := end.(json.Delim)
	if !ok || endDelimiter != '}' {
		return fmt.Errorf("request object is not closed")
	}
	var extra json.RawMessage
	if err := decoder.Decode(&extra); err == nil {
		return fmt.Errorf("request body contains multiple JSON values")
	} else if err.Error() != "EOF" {
		return fmt.Errorf("decode request tail: %w", err)
	}
	return nil
}

func decodeNonEmptyString(decoder *json.Decoder, field string) (string, error) {
	value, err := decoder.Token()
	if err != nil {
		return "", fmt.Errorf("decode %s: %w", field, err)
	}
	result, valid := value.(string)
	if !valid || result == "" || strings.TrimSpace(result) != result {
		return "", fmt.Errorf("%s must be a non-empty string without boundary whitespace", field)
	}
	return result, nil
}

func decodeBool(decoder *json.Decoder, field string) (bool, error) {
	value, err := decoder.Token()
	if err != nil {
		return false, fmt.Errorf("decode %s: %w", field, err)
	}
	result, valid := value.(bool)
	if !valid {
		return false, fmt.Errorf("%s must be a boolean", field)
	}
	return result, nil
}
