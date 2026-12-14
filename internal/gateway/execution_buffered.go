package gateway

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	jsonv2 "encoding/json/v2"
	"fmt"
	"gpt-load/internal/execution"
	platformheader "gpt-load/internal/platform/httpheader"
	"gpt-load/internal/platform/redact"
	"gpt-load/internal/protocol"
	"gpt-load/internal/usage"
	"net/http"
	"strings"
)

func (forwarder *ExecutionForwarder) prepareBufferedResult(
	input ForwardInput,
	result UpstreamResult,
) UpstreamResult {
	if forwarder == nil || !result.HasResponse() {
		return result
	}
	representation := forwarder.representation
	if representation == nil {
		representation = &responseProcessor{redactor: redact.New()}
	}
	secrets := append([]string(nil), input.CredentialSecrets...)
	if input.APIKey != "" {
		secrets = append(secrets, input.APIKey)
	}
	if result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices {
		policy := classifyResponseBody(input.Request.Method, result.StatusCode)
		if !policy.readBody {
			if err := validateStreamContentEncoding(result.Header); err != nil ||
				(result.StatusCode == http.StatusPartialContent && !hasSafeHeadContentRange(result.Header)) {
				return executionRepresentationFailure(result, fmt.Errorf("%w: invalid bodyless response representation", ErrUpstreamProtocol))
			}
			headers := sanitizeForwardResponseHeaders(result.Header, input, secrets...)
			var writeBody bool
			headers, writeBody = normalizeBufferedResponse(input.Request.Method, result.StatusCode, headers, nil)
			if writeBody {
				return executionRepresentationFailure(result, fmt.Errorf("%w: bodyless response requires a body", ErrUpstreamProtocol))
			}
			result.Header = headers
			result.Body = nil
			return result
		}
		prepared, err := representation.prepareSuccessRepresentation(
			input, result.StatusCode, result.Header, result.Body, secrets,
		)
		if err != nil {
			return executionRepresentationFailure(result, err)
		}
		result.Header = prepared.headers
		result.Body = prepared.downstream
		result.ClassificationBody = prepared.inspectable
		return result
	}
	if result.ExecutionError != nil &&
		(input.RouteMode == execution.RouteConverted || len(result.Body) == 0) {
		result.Body = encodeClientErrorBody(input.ClientProtocol, result.StatusCode, *result.ExecutionError)
		result.Header = result.Header.Clone()
		if result.Header == nil {
			result.Header = make(http.Header)
		}
		deleteHeaderField(result.Header, "Content-Encoding")
		deleteHeaderField(result.Header, "Content-Length")
		invalidateRewrittenBodyHeaders(result.Header)
		result.Header.Set("Content-Type", "application/json")
	}
	prepared := representation.prepareErrorRepresentation(input, result.Header, result.Body, secrets)
	result.Header = prepared.headers
	result.Body = prepared.downstream
	result.ClassificationBody = prepared.classification
	return result
}

func encodeClientErrorBody(
	clientProtocol protocol.Protocol,
	status int,
	evidence execution.ErrorEvidence,
) []byte {
	message := strings.TrimSpace(evidence.Summary)
	if message == "" {
		message = "upstream request failed"
	}
	typeValue := strings.TrimSpace(evidence.Type)
	if typeValue == "" {
		switch evidence.Hint {
		case execution.FailureHintInvalidCredential:
			typeValue = "authentication_error"
		case execution.FailureHintRateLimited:
			typeValue = "rate_limit_error"
		case execution.FailureHintModelUnavailable:
			typeValue = "model_not_found"
		default:
			typeValue = "api_error"
		}
	}
	codeValue := strings.TrimSpace(evidence.Code)

	var value any
	switch clientProtocol {
	case protocol.Anthropic:
		payload := struct {
			Type  string `json:"type"`
			Error struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}{Type: "error"}
		payload.Error.Type = typeValue
		payload.Error.Message = message
		value = payload
	case protocol.Gemini:
		if status < 100 || status > 599 {
			status = http.StatusBadGateway
		}
		if codeValue == "" {
			codeValue = strings.ToUpper(typeValue)
		}
		payload := struct {
			Error struct {
				Code    int    `json:"code"`
				Message string `json:"message"`
				Status  string `json:"status"`
			} `json:"error"`
		}{}
		payload.Error.Code = status
		payload.Error.Message = message
		payload.Error.Status = codeValue
		value = payload
	default:
		payload := struct {
			Error struct {
				Message string `json:"message"`
				Type    string `json:"type"`
				Code    string `json:"code,omitempty"`
			} `json:"error"`
		}{}
		payload.Error.Message = message
		payload.Error.Type = typeValue
		payload.Error.Code = codeValue
		value = payload
	}
	body, err := json.Marshal(value)
	if err != nil {
		return []byte(`{"error":{"message":"upstream request failed","type":"api_error"}}`)
	}
	return body
}

func executionRepresentationFailure(result UpstreamResult, err error) UpstreamResult {
	evidence := execution.ErrorEvidence{
		Kind: execution.ErrorKindInternal, OriginHint: execution.ErrorOriginInternal,
		ScopeHint: execution.ErrorScopeRequest, Code: "response_representation_invalid",
		Summary:      "Upstream response representation could not be processed.",
		ReplaySafety: execution.ReplaySafetyUnknown,
	}
	if result.ResponseStarted {
		evidence.StatusCode = result.StatusCode
	}
	return UpstreamResult{
		Err:               err,
		StatusCode:        result.StatusCode,
		RequestWritten:    result.RequestWritten,
		DispatchState:     result.DispatchState,
		ResponseStarted:   result.ResponseStarted,
		UpstreamProtocol:  result.UpstreamProtocol,
		AppliedReasoning:  result.AppliedReasoning.Clone(),
		UpstreamRequestID: result.UpstreamRequestID,
		ExecutionError:    &evidence,
		ErrorSummary:      evidence.Summary,
	}
}

func newExecutionAttemptSpec(input ForwardInput) (execution.AttemptSpec, error) {
	if input.Request == nil {
		return execution.AttemptSpec{}, fmt.Errorf("request is required")
	}
	headers := cloneEndToEndHeaders(input.Request.Header)
	removeDownstreamCredentials(headers)
	for name, value := range input.Group.HeaderRules.Set {
		headers.Set(name, strings.ReplaceAll(value, "${API_KEY}", input.APIKey))
	}
	for _, name := range input.Group.HeaderRules.Remove {
		headers.Del(name)
	}
	for name, value := range input.Group.HeaderRules.Default {
		hasValue := false
		for _, existing := range headers.Values(name) {
			if strings.TrimSpace(existing) != "" {
				// The SDK sends a single User-Agent, not the full value list.
				if strings.EqualFold(name, "User-Agent") && strings.TrimSpace(headers.Get(name)) == "" {
					headers.Set(name, existing)
				}
				hasValue = true
				break
			}
		}
		if !hasValue {
			headers.Set(name, strings.ReplaceAll(value, "${API_KEY}", input.APIKey))
		}
	}
	sanitizeUpstreamRequestHeaders(headers)
	headers.Set("Accept-Encoding", "identity")
	body := input.Request.Body
	if input.Group.ResponsesReasoningStatusFilterEnabled &&
		input.ClientProtocol == protocol.OpenAIResponses &&
		input.Operation == execution.OperationResponsesCreate {
		rewritten, err := removeResponsesReasoningStatus(body)
		if err != nil {
			return execution.AttemptSpec{}, err
		}
		body = rewritten
	}
	spec := execution.NewAttemptSpec(execution.AttemptSpec{
		RequestID:                 input.RequestID,
		AttemptID:                 input.AttemptID,
		Sequence:                  input.AttemptSequence,
		ChannelID:                 input.ChannelID,
		RouteMode:                 input.RouteMode,
		ClientProtocol:            input.ClientProtocol,
		Operation:                 input.Operation,
		RouteRequirement:          input.RouteRequirement,
		ResponsesStorePreference:  input.ResponsesStorePreference,
		ResponsesStoreDowngraded:  input.ResponsesStoreDowngraded,
		ClientModel:               input.ExternalModel,
		UpstreamModel:             input.UpstreamModelID,
		Method:                    input.Request.Method,
		Path:                      input.Request.Path,
		RawQuery:                  input.Request.RawQuery,
		Header:                    headers,
		ConfiguredHeaders:         input.Group.HeaderRules.ConfiguredNames(),
		ConfiguredParameters:      input.ConfiguredParameters,
		ReasoningEffortOverridden: input.ReasoningEffortOverridden,
		Body:                      body,
		IncludeUsage:              input.ObserveUsage,

		ContinuityKey: input.ContinuityKey,
		TargetConfig:  input.TargetConfig,
		Timeouts: execution.AttemptTimeouts{
			FirstByte:   input.Group.Timeouts.FirstByte,
			Request:     input.Group.Timeouts.Request,
			StreamTotal: input.Group.Timeouts.StreamTotal,
			StreamIdle:  input.Group.Timeouts.StreamIdle,
		},
		Credential:       input.Credential,
		Proxy:            input.Proxy,
		ProxyFingerprint: input.ProxyFingerprint,
	})
	if spec.ResponsesStoreDowngraded {
		body, err := forceStatelessResponsesRequest(spec.Body)
		if err != nil {
			return execution.AttemptSpec{}, err
		}
		spec.Body = body
		platformheader.StripRepresentationMetadata(spec.Header)
	}
	if err := spec.Validate(); err != nil {
		return execution.AttemptSpec{}, err
	}
	return spec, nil
}

const (
	// upstreamContentFilterCode marks a successful upstream response that a
	// content filter blocked and that carried no assistant content. GPT-Load
	// records the attempt as a client error instead of a silent success.
	upstreamContentFilterCode = "upstream_content_filter"
	// upstreamContentFilterSummary is the fixed classification text of that
	// evidence.
	upstreamContentFilterSummary = "upstream response was blocked by content filter and contained no assistant content"
	// upstreamEmptyCompletionCode marks a successful non-streaming completion
	// whose usage proves generation occurred but whose assistant messages carry
	// no known payload.
	upstreamEmptyCompletionCode    = "upstream_empty_completion"
	upstreamEmptyCompletionSummary = "upstream response completed without assistant payload"
)

// blockedChatCompletion reports whether a successful non-streaming OpenAI Chat
// Completions response finished with "content_filter" while the first choice
// released no assistant content. Detection reads the upstream shape only: the
// body passed to the client stays untouched.
func blockedChatCompletion(protocolValue protocol.Protocol, statusCode int, body []byte) bool {
	if protocolValue != protocol.OpenAICompletions ||
		statusCode < http.StatusOK || statusCode >= http.StatusMultipleChoices ||
		len(body) == 0 {
		return false
	}
	var envelope struct {
		Choices []struct {
			Message struct {
				Content jsontext.Value `json:"content"`
			} `json:"message"`
			FinishReason jsontext.Value `json:"finish_reason"`
		} `json:"choices"`
	}
	if jsonv2.Unmarshal(body, &envelope) != nil || len(envelope.Choices) == 0 {
		return false
	}
	var finishReason string
	if jsonv2.Unmarshal(envelope.Choices[0].FinishReason, &finishReason) != nil ||
		finishReason != "content_filter" {
		return false
	}
	return !hasAssistantAnswer(envelope.Choices[0].Message.Content)
}

// hasAssistantAnswer reports whether message.content carries an answer the
// client can use. A missing, null, empty-string or empty-container content is
// no answer; every other JSON value is.
func hasAssistantAnswer(content jsontext.Value) bool {
	switch string(bytes.TrimSpace(content)) {
	case "", "null", `""`, "[]", "{}":
		return false
	default:
		return true
	}
}

// emptyChatCompletion reports a complete, successful OpenAI Chat Completions
// response that proves output tokens were generated but contains no known
// assistant payload. It only inspects the classification copy; the raw body is
// never rewritten or replaced for the client.
func emptyChatCompletion(
	protocolValue protocol.Protocol,
	statusCode int,
	body []byte,
	resultUsage usage.Result,
) bool {
	if protocolValue != protocol.OpenAICompletions ||
		statusCode < http.StatusOK || statusCode >= http.StatusMultipleChoices ||
		resultUsage.State != usage.StateComplete || resultUsage.Tokens.Output <= 0 ||
		len(body) == 0 {
		return false
	}

	var envelope map[string]json.RawMessage
	if jsonv2.Unmarshal(body, &envelope) != nil {
		return false
	}
	var rawChoices []json.RawMessage
	if jsonv2.Unmarshal(envelope["choices"], &rawChoices) != nil || len(rawChoices) == 0 {
		return false
	}
	for _, rawChoice := range rawChoices {
		var choice map[string]json.RawMessage
		if jsonv2.Unmarshal(rawChoice, &choice) != nil || !emptyCompletionChoice(choice) {
			return false
		}
	}
	return true
}

func emptyCompletionChoice(choice map[string]json.RawMessage) bool {
	rawMessage, ok := choice["message"]
	if !ok {
		return false
	}
	var message map[string]json.RawMessage
	if jsonv2.Unmarshal(rawMessage, &message) != nil {
		return false
	}
	var role string
	if jsonv2.Unmarshal(message["role"], &role) != nil || role != "assistant" {
		return false
	}

	for field := range message {
		switch field {
		case "role", "content", "tool_calls", "function_call", "refusal",
			"reasoning_content", "reasoning", "audio":
		default:
			return false
		}
	}
	for _, field := range []string{
		"content", "tool_calls", "function_call", "refusal",
		"reasoning_content", "reasoning", "audio",
	} {
		if value, exists := message[field]; exists && hasJSONPayload(value) {
			return false
		}
	}

	if rawFinishReason, exists := choice["finish_reason"]; exists {
		if bytes.Equal(bytes.TrimSpace(rawFinishReason), []byte("null")) {
			return false
		}
		var finishReason string
		if jsonv2.Unmarshal(rawFinishReason, &finishReason) != nil ||
			(finishReason != "" && finishReason != "stop") {
			return false
		}
	}
	return true
}

func hasJSONPayload(value json.RawMessage) bool {
	value = bytes.TrimSpace(value)
	if len(value) == 0 || bytes.Equal(value, []byte("null")) {
		return false
	}
	switch value[0] {
	case '"':
		var stringValue string
		return jsonv2.Unmarshal(value, &stringValue) != nil || stringValue != ""
	case '[':
		var arrayValue []json.RawMessage
		return jsonv2.Unmarshal(value, &arrayValue) != nil || len(arrayValue) > 0
	case '{':
		var objectValue map[string]json.RawMessage
		return jsonv2.Unmarshal(value, &objectValue) != nil || len(objectValue) > 0
	default:
		return true
	}
}
