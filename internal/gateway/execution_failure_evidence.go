package gateway

import (
	"encoding/json"
	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/platform/redact"
	"net/http"
	"strings"
)

func classifyGatewayFailureEvidence(result UpstreamResult) UpstreamResult {
	if result.ExecutionError == nil {
		return result
	}
	evidence := result.ExecutionError.Clone()
	statusCode := result.StatusCode
	if statusCode == 0 {
		statusCode = evidence.StatusCode
	}
	if evidence.Hint == "" && !isBareModelNotFound(statusCode, evidence.Type, evidence.Code, evidence.Summary) {
		evidence.Hint = channel.FailureHint(
			statusCode,
			evidence.Type,
			evidence.Code,
			evidence.Summary,
		)
	}
	if evidence.ScopeHint == "" {
		if statusCode != http.StatusNotFound || hasExplicitModelFailureMarker(evidence.Type, evidence.Code, evidence.Summary) {
			switch channel.ClassifyFailure(statusCode, evidence.Type, evidence.Code, evidence.Summary) {
			case channel.FailureClassCredential, channel.FailureClassBilling:
				evidence.ScopeHint = execution.ErrorScopeCredential
			case channel.FailureClassModel:
				evidence.ScopeHint = execution.ErrorScopeModel
			}
		}
	}
	evidence.StatusCode = statusCode
	result.ExecutionError = &evidence
	if result.ErrorSummary == "" {
		result.ErrorSummary = evidence.Summary
	}
	return result
}

func isBareModelNotFound(statusCode int, values ...string) bool {
	return statusCode == http.StatusNotFound && !hasExplicitModelFailureMarker(values...)
}

func hasExplicitModelFailureMarker(values ...string) bool {
	value := strings.ToLower(strings.Join(values, " "))
	for _, marker := range []string{
		"model_not_found", "model not found", "model_not_available",
		"model unavailable", "deployment_not_found", "unsupported_model",
		"model_access_denied", "model permission denied", "model not authorized",
	} {
		if strings.Contains(value, marker) {
			return true
		}
	}
	return false
}

func invalidExecutionStreamResult(
	result execution.StreamResult,
	ready *execution.StreamEvent,
	committed bool,
) execution.StreamResult {

	dispatchState := execution.DispatchNotSent
	if result.DispatchState == execution.DispatchLocal && !committed && ready == nil {
		dispatchState = execution.DispatchLocal
	} else if committed || ready != nil || result.DispatchState == execution.DispatchMaybeSent ||
		result.ResponseStarted || result.StatusCode != 0 || len(result.Header) > 0 {
		dispatchState = execution.DispatchMaybeSent
	}
	normalized := execution.StreamResult{DispatchState: dispatchState}
	if ready != nil {
		normalized.ResponseStarted = true
		normalized.StatusCode = ready.StatusCode
		normalized.Header = ready.Header.Clone()
		normalized.UpstreamRequestID = ready.UpstreamRequestID
	}
	evidence := execution.ErrorEvidence{
		Kind:         execution.ErrorKindInternal,
		OriginHint:   execution.ErrorOriginInternal,
		ScopeHint:    execution.ErrorScopeRequest,
		Code:         "attempt_result_contract_invalid",
		Summary:      "Attempt executor returned an invalid result.",
		ReplaySafety: execution.ReplaySafetyUnknown,
	}
	if normalized.ResponseStarted {
		evidence.StatusCode = normalized.StatusCode
	}
	normalized.Error = &evidence
	return normalized
}

func firstStreamErrorEvidence(
	payload []byte,
	existing *execution.ErrorEvidence,
	statusCode int,
	requestID string,
	summary string,
	redactor *redact.Redactor,
	knownSecrets []string,
) *execution.ErrorEvidence {
	evidence := execution.ErrorEvidence{
		Kind:       execution.ErrorKindProvider,
		StatusCode: statusCode,
		Summary:    summary,
		RequestID:  requestID,
	}
	if existing != nil {
		evidence = existing.Clone()
		evidence.Kind = execution.ErrorKindProvider
		if evidence.StatusCode == 0 {
			evidence.StatusCode = statusCode
		}
		if evidence.Summary == "" {
			evidence.Summary = summary
		}
		if evidence.RequestID == "" {
			evidence.RequestID = requestID
		}
	}

	type errorObject struct {
		Type    string          `json:"type"`
		Code    json.RawMessage `json:"code"`
		Status  string          `json:"status"`
		Message string          `json:"message"`
	}
	var envelope struct {
		Type     string          `json:"type"`
		Code     json.RawMessage `json:"code"`
		Error    errorObject     `json:"error"`
		Response struct {
			Error errorObject `json:"error"`
		} `json:"response"`
	}
	if json.Unmarshal(payload, &envelope) != nil {
		return &evidence
	}
	providerError := envelope.Error
	if providerError.Type == "" && len(providerError.Code) == 0 &&
		providerError.Status == "" && providerError.Message == "" {
		providerError = envelope.Response.Error
	}
	typeValue := providerError.Type
	if typeValue == "" && !strings.EqualFold(envelope.Type, "error") {
		typeValue = envelope.Type
	}
	codeValue := streamErrorEvidenceScalar(providerError.Code)
	if codeValue == "" {
		codeValue = streamErrorEvidenceScalar(envelope.Code)
	}
	if codeValue == "" {
		codeValue = providerError.Status
	}
	typeValue = sanitizeStreamErrorEvidenceValue(redactor, typeValue, knownSecrets)
	codeValue = sanitizeStreamErrorEvidenceValue(redactor, codeValue, knownSecrets)
	statusValue := sanitizeStreamErrorEvidenceValue(redactor, providerError.Status, knownSecrets)
	if evidence.Type == "" {
		evidence.Type = typeValue
	}
	if evidence.Code == "" {
		evidence.Code = codeValue
	}
	if evidence.Hint == "" {
		evidence.Hint = streamErrorFailureHint(
			statusCode,
			typeValue,
			codeValue,
			statusValue,
		)
	}
	evidence.OriginHint = execution.ErrorOriginUpstream
	switch evidence.Hint {
	case execution.FailureHintInvalidCredential,
		execution.FailureHintRefreshRequired,
		execution.FailureHintReauthorizationRequired,
		execution.FailureHintInsufficientBalance:
		evidence.ScopeHint = execution.ErrorScopeCredential
	case execution.FailureHintModelUnavailable,
		execution.FailureHintCandidateUnavailable:
		evidence.ScopeHint = execution.ErrorScopeModel
	case execution.FailureHintRequestRejected:
		evidence.ScopeHint = execution.ErrorScopeRequest
	case execution.FailureHintHostError:
		evidence.ScopeHint = execution.ErrorScopeGroup
	}
	if evidence.ReplaySafety == "" && streamBootstrapCapacityRejection(evidence.Code) {
		evidence.ReplaySafety = execution.ReplaySafetyRejectedBeforeProcessing
	}
	return &evidence
}

func streamBootstrapCapacityRejection(codeValue string) bool {
	codeValue = strings.ToLower(strings.TrimSpace(codeValue))
	return codeValue == "server_is_overloaded" || codeValue == "rate_limit_exceeded"
}

func streamErrorEvidenceScalar(value json.RawMessage) string {
	value = json.RawMessage(strings.TrimSpace(string(value)))
	if len(value) == 0 || string(value) == "null" {
		return ""
	}
	var text string
	if json.Unmarshal(value, &text) == nil {
		return text
	}
	var number json.Number
	if json.Unmarshal(value, &number) == nil {
		return number.String()
	}
	return ""
}

func sanitizeStreamErrorEvidenceValue(
	redactor *redact.Redactor,
	value string,
	knownSecrets []string,
) string {
	value = sanitizeErrorSummary(redactor, value, knownSecrets...)
	const maxEvidenceRunes = 128
	runes := []rune(value)
	if len(runes) > maxEvidenceRunes {
		return string(runes[:maxEvidenceRunes])
	}
	return value
}

func streamErrorFailureHint(statusCode int, values ...string) execution.FailureHint {
	// A bare 404 carries no model evidence; upgrading it would cool the whole
	// credential for an unknown routing failure (run finding F-16).
	if statusCode == http.StatusNotFound && !hasExplicitModelFailureMarker(values...) {
		return ""
	}
	if hint := channel.FailureHint(statusCode, values...); hint != "" {
		return hint
	}
	if statusCode >= http.StatusInternalServerError && statusCode <= 599 {
		return execution.FailureHintHostError
	}
	return ""
}

// A provider can label a pool miss invalid_request_error. Only promote these
// explicit HTTP refusals, not a bare status or a generic permission error.
func providerRefusal(e *execution.ErrorEvidence, status int) execution.FailureHint {
	if e == nil || (e.Kind != execution.ErrorKindHTTP && e.Kind != execution.ErrorKindProvider) ||
		(e.Hint != "" && e.Hint != execution.FailureHintRequestRejected) {
		return ""
	}
	switch status {
	case http.StatusForbidden:
		if strings.HasPrefix(strings.ToLower(e.Summary), "your opencode go subscription has ended.") {
			return execution.FailureHintInsufficientBalance
		}
	case http.StatusNotFound:
		if model, ok := strings.CutPrefix(strings.ToLower(e.Summary), "model '"); ok {
			name, reason, quoted := strings.Cut(model, "'")
			if quoted && name != "" && strings.TrimSuffix(reason, ".") == " is not available in the configured go pool" {
				return execution.FailureHintModelUnavailable
			}
		}
	}
	return ""
}
