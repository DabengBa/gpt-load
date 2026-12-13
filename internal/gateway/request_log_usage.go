package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/platform/redact"
	"gpt-load/internal/pricing"
	"gpt-load/internal/state"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
	"net/http"
	"sort"
	"strings"
	"unicode/utf8"
)

func (recorder *requestRecorder) bindUsage(
	attemptIndex int,
	result usage.Result,
	applicable bool,
) {
	if recorder == nil || attemptIndex < 0 || attemptIndex >= len(recorder.attempts) {
		return
	}
	attempt := recorder.attempts[attemptIndex]
	if attempt.DispatchState == execution.DispatchLocal {
		recorder.usage = notApplicableUsageObservation()
		return
	}
	if attempt.GroupID == 0 || attempt.ChannelID == "" || attempt.CredentialID == 0 || attempt.Sequence < 1 {
		return
	}
	frozen := frozenAttemptPricing{}
	if attemptIndex < len(recorder.attemptPricing) {
		frozen = recorder.attemptPricing[attemptIndex]
	}
	usageApplicable := recorder.usageApplicable
	requestDiagnostics := recorder.usageDiagnostics
	pricingMode := recorder.requestedPricingMode
	if frozen.metadataSet {
		usageApplicable = frozen.applicable
		requestDiagnostics = frozen.usageDiagnostics
		pricingMode = frozen.pricingMode
		recorder.setReasoning(frozen.reasoning)
	}
	if !applicable || !usageApplicable {
		result = usage.Result{State: usage.StateNotApplicable}
	} else if !validCapturedUsage(result) {
		result = usage.Result{State: usage.StateMissing}
	} else {
		result.Diagnostics.Merge(requestDiagnostics)
	}
	pricingMode = effectivePricingMode(pricingMode)
	pricingObservation := quoteFrozenAttempt(frozen, result, pricingMode)
	recorder.attempts[attemptIndex].Pricing = pricingObservation
	recorder.attempts[attemptIndex].Usage = result
	recorder.usage = telemetry.UsageObservation{
		Result:          result,
		GroupID:         attempt.GroupID,
		ChannelID:       attempt.ChannelID,
		CredentialID:    attempt.CredentialID,
		AttemptSequence: attempt.Sequence,
		Pricing:         pricingObservation,
	}
}

func quoteFrozenAttempt(
	frozen frozenAttemptPricing,
	result usage.Result,
	pricingMode pricing.Mode,
) telemetry.PricingObservation {
	observation := telemetry.PricingObservation{
		UpstreamModel:       frozen.upstreamModel,
		CostState:           string(pricing.CostStateUnpriced),
		PricingCompleteness: string(pricing.CompletenessUnavailable),
	}
	if result.State == usage.StateNotApplicable || !frozen.applicable {
		observation.CostState = string(pricing.CostStateNotApplicable)
		observation.PricingCompleteness = string(pricing.CompletenessNotApplicable)
		return observation
	}
	if frozen.upstreamModel == "" {
		return observation
	}
	identity := pricing.Identity{
		ChannelID: frozen.channelID,
		ModelID:   frozen.upstreamModel,
	}
	quote, receipt := frozen.table.QuoteForModeWithReceipt(identity, result, pricingMode)
	if receipt == nil && reportedUsage(result) {
		// No rate is not no usage. Reuse the existing v7 unpriced-line format
		// to retain quantities without inventing a price or changing the quote.
		if unpriced, err := pricing.NewTable([]pricing.Rule{{Identity: identity}}); err == nil {
			_, receipt = unpriced.QuoteForModeWithReceipt(identity, result, pricingMode)
		}
	}
	observation.CostState = string(quote.State)
	observation.PricingCompleteness = string(quote.Completeness)
	observation.EstimatedCostNanoUSD = int64(quote.EstimatedCostNanoUSD)
	if receipt != nil {
		if encoded, err := json.Marshal(receipt); err == nil {
			observation.ReceiptJSON = string(encoded)
		}
	}
	return observation
}

func effectivePricingMode(requestedMode pricing.Mode) pricing.Mode {
	if requestedMode.Valid() {
		return requestedMode
	}
	return pricing.ModeStandard
}

func reportedUsage(result usage.Result) bool {
	return result.State == usage.StateComplete || result.State == usage.StatePartial
}

func (recorder *requestRecorder) bindFailedAttemptUsage(attemptIndex int) {
	if recorder == nil || attemptIndex < 0 || attemptIndex >= len(recorder.attempts) {
		return
	}
	result := recorder.attempts[attemptIndex].Usage
	recorder.bindUsage(attemptIndex, result, reportedUsage(result))
}

func (recorder *requestRecorder) completeTransport(
	value reason,
	upstreamModel string,
	attemptIndex int,
) {
	if recorder == nil {
		return
	}
	summary := value.Message
	if attemptIndex >= 0 && attemptIndex < len(recorder.attempts) && recorder.attempts[attemptIndex].ErrorSummary != "" {
		summary = recorder.attempts[attemptIndex].ErrorSummary
	}
	recorder.outcome = requestOutcome{
		status: telemetry.RequestStatusError, statusCode: value.Status,
		errorCode: value.Code, errorSummary: summary, upstreamModel: upstreamModel,
	}
	recorder.bindFailedAttemptUsage(attemptIndex)
}

func (recorder *requestRecorder) completeCanceled(
	ctx context.Context,
	status int,
	attemptIndex int,
) {
	if recorder == nil {
		return
	}
	code := cancellationErrorCode(ctx)
	upstreamModel := recorder.outcome.upstreamModel
	if attemptIndex >= 0 && attemptIndex < len(recorder.attempts) {
		upstreamModel = recorder.attempts[attemptIndex].UpstreamModel
		recorder.attempts[attemptIndex].ErrorCode = code
		recorder.attempts[attemptIndex].ErrorSummary = fixedErrorSummary(code)
	}
	recorder.outcome = requestOutcome{
		status: telemetry.RequestStatusCanceled, statusCode: status,
		errorCode: code, errorSummary: fixedErrorSummary(code),
		upstreamModel: upstreamModel,
	}
	recorder.bindFailedAttemptUsage(attemptIndex)
}

func (recorder *requestRecorder) completeDownstreamWrite(status int) {
	if recorder == nil {
		return
	}
	recorder.outcome.status = telemetry.RequestStatusIncomplete
	recorder.outcome.statusCode = status
	recorder.outcome.errorCode = "downstream_write_failed"
	recorder.outcome.errorSummary = fixedErrorSummary("downstream_write_failed")
}

func (recorder *requestRecorder) completeMissingOutcome(written bool, statusCode int) {
	if recorder == nil || recorder.outcome.status != "" {
		return
	}
	recorder.outcome = requestOutcome{
		status:       telemetry.RequestStatusError,
		statusCode:   http.StatusInternalServerError,
		errorCode:    "internal_error",
		errorSummary: fixedErrorSummary("internal_error"),
	}
	if written {
		recorder.outcome.status = telemetry.RequestStatusIncomplete
		recorder.outcome.statusCode = statusCode
	}
}

func telemetryAction(decision health.Decision) telemetry.Action {
	switch decision.LegacyAction() {
	case health.ActionRetry:
		return telemetry.ActionRetry
	case health.ActionCooldownCredential:
		return telemetry.ActionCooldownCredential
	case health.ActionFailCredential:
		return telemetry.ActionFailCredential
	case health.ActionSkipGroup:
		return telemetry.ActionSkipGroup
	default:
		return telemetry.ActionTerminate
	}
}

// isUpstreamDiagnosticErrorCode reports whether a 2xx execution error code is a
// gateway diagnostic rather than an upstream failure status. Such codes are
// recorded as failed requests even though the client still receives the raw
// upstream response.
func isUpstreamDiagnosticErrorCode(code string) bool {
	return code == upstreamContentFilterCode || code == upstreamEmptyCompletionCode
}

func upstreamErrorCode(result UpstreamResult, category health.FailureCategory) string {
	if result.ExecutionError != nil {
		switch result.ExecutionError.Code {
		case "credential_decrypt_failed",
			"credential_normalization_failed",
			"group_proxy_prepare_failed",
			"server_is_overloaded",
			"rate_limit_exceeded",
			upstreamContentFilterCode,
			upstreamEmptyCompletionCode:
			return result.ExecutionError.Code
		}
	}
	switch {
	case errors.Is(result.Err, context.Canceled):
		return "client_canceled"
	case errors.Is(result.Err, ErrUpstreamProtocol):
		return "upstream_protocol_error"
	case isTimeoutError(result.Err):
		return "upstream_timeout"
	case result.Err != nil && !result.RequestWritten:
		return "upstream_connect_failed"
	case result.Err != nil:
		return "upstream_error"
	}
	switch category {
	case health.FailureCategoryOK:
		return ""
	case health.FailureCategoryRateLimited:
		return "upstream_rate_limited"
	case health.FailureCategoryModelUnavailable:
		return "upstream_model_unavailable"
	case health.FailureCategoryInvalidKey:
		return "upstream_invalid_key"
	case health.FailureCategoryUpstreamHostError:
		return "upstream_host_error"
	case health.FailureCategoryClientError:
		return "upstream_client_error"
	case health.FailureCategoryConversionUnsupported:
		return "protocol_conversion_unsupported"
	case health.FailureCategoryDownstreamCancel:
		return "client_canceled"
	case health.FailureCategoryAuthenticationRequired:
		return "upstream_authentication_required"
	case health.FailureCategoryBilling:
		return "upstream_insufficient_balance"
	default:
		return "upstream_error"
	}
}

// defaultErrorSummary is the classification text for codes outside the catalog.
// It is part of the fixed catalog even though it has no dedicated code: any
// unknown code resolves to it.
const defaultErrorSummary = "Upstream request failed."

// fixedErrorSummaries is the closed set of gateway classification texts. A
// summary outside this set is provider-, channel- or execution-derived and
// therefore carries information the fixed text cannot.
var fixedErrorSummaries = map[string]string{
	"upstream_rate_limited":            "Upstream rate limited the request.",
	"upstream_model_unavailable":       "The requested upstream model is unavailable.",
	"upstream_invalid_key":             "The upstream credential was rejected.",
	"upstream_authentication_required": "The upstream credential requires authentication.",
	"upstream_insufficient_balance":    "The upstream credential has insufficient balance.",
	"upstream_host_error":              "The upstream service returned a server error.",
	"upstream_client_error":            "The upstream service rejected the request.",
	"upstream_connect_failed":          "Could not connect to an upstream service.",
	"upstream_timeout":                 "Upstream request timed out.",
	"upstream_protocol_error":          "Upstream returned an unsupported response.",
	"protocol_conversion_unsupported":  "No upstream target could preserve or convert the request.",
	"upstream_sse_error":               "Upstream stream reported an error.",
	"upstream_failed":                  "The upstream attempt failed before any response content was released.",
	"upstream_stream_terminated":       "Upstream stream terminated before completion.",
	"upstream_stream_idle_timeout":     "Upstream stream timed out while idle.",
	"upstream_response_incomplete":     defaultErrorSummary,
	"downstream_write_failed":          "The downstream response could not be completed.",
	"internal_error":                   "The request failed due to an internal error.",
	"request_body_read_timeout":        "Request body read timed out before it completed.",
	"client_canceled":                  "The client canceled the request.",
	"server_shutdown":                  "The server canceled the request during shutdown.",
}

func fixedErrorSummary(code string) string {
	if summary, exists := fixedErrorSummaries[code]; exists {
		return summary
	}
	return defaultErrorSummary
}

// isFixedErrorSummary reports whether the summary is one of the gateway
// classification texts rather than a provider-derived message. The default
// classification text is included, because any code outside the catalog (for
// example "upstream_response_incomplete" before it was listed) resolves to it.
func isFixedErrorSummary(summary string) bool {
	if summary == "" {
		return false
	}
	if summary == defaultErrorSummary {
		return true
	}
	for _, value := range fixedErrorSummaries {
		if summary == value {
			return true
		}
	}
	return false
}

func summarizeErrorBody(
	redactor *redact.Redactor,
	body []byte,
	fallback string,
	knownSecrets ...string,
) string {
	summary := allowedErrorSummary(body)
	if summary == "" {
		summary = fallback
	}
	return sanitizeErrorSummary(redactor, summary, knownSecrets...)
}

func sanitizeErrorSummary(
	redactor *redact.Redactor,
	summary string,
	knownSecrets ...string,
) string {
	summary = strings.ToValidUTF8(summary, "\uFFFD")
	if redactor != nil {
		summary = redactor.String(summary, knownSecrets...)
	}
	summary = normalizeErrorSummaryWhitespace(summary)
	if redactor != nil {
		summary = redactor.String(summary, knownSecrets...)
	}
	if len(summary) <= maxRequestLogSummaryBytes {
		return summary
	}
	prefixBytes := maxRequestLogSummaryBytes - len(requestLogTruncatedMarker)
	for prefixBytes > 0 && !utf8.ValidString(summary[:prefixBytes]) {
		prefixBytes--
	}
	return summary[:prefixBytes] + requestLogTruncatedMarker
}

func resolvedErrorSummarySecretValues(
	apiKey string,
	rules state.HeaderRules,
	knownSecrets ...string,
) []string {
	secrets := make([]string, 0, len(knownSecrets)+(len(rules.Set)+len(rules.Default))*2+1)
	seen := make(map[string]struct{})
	appendSecret := func(secret string) {
		if secret == "" {
			return
		}
		if _, exists := seen[secret]; exists {
			return
		}
		seen[secret] = struct{}{}
		secrets = append(secrets, secret)
		normalized := normalizeErrorSummaryWhitespace(
			strings.ToValidUTF8(secret, "\uFFFD"),
		)
		if normalized == "" || normalized == secret {
			return
		}
		if _, exists := seen[normalized]; exists {
			return
		}
		seen[normalized] = struct{}{}
		secrets = append(secrets, normalized)
	}
	for _, secret := range knownSecrets {
		appendSecret(secret)
	}
	appendSecret(apiKey)
	for _, value := range rules.Set {
		appendSecret(value)
		appendSecret(strings.ReplaceAll(value, "${API_KEY}", apiKey))
	}
	for _, value := range rules.Default {
		appendSecret(value)
		appendSecret(strings.ReplaceAll(value, "${API_KEY}", apiKey))
	}
	sort.SliceStable(secrets, func(left, right int) bool {
		return len(secrets[left]) > len(secrets[right])
	})
	return secrets
}

func normalizeErrorSummaryWhitespace(value string) string {
	return strings.Join(strings.Fields(value), " ")
}

func allowedErrorSummary(body []byte) string {
	return redact.ExtractErrorMessage(body)
}
