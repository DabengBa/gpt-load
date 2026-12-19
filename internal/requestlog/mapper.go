package requestlog

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"

	"gpt-load/internal/affinity"
	"gpt-load/internal/health"
	"gpt-load/internal/platform/epochms"
	"gpt-load/internal/platform/redact"
	"gpt-load/internal/pricing"
	"gpt-load/internal/storage/models"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
)

const (
	maxSummaryBytes = 4096
	maxModelBytes   = 255
	truncatedMarker = "...[truncated]"
)

func mapEvent(
	redactor *redact.Redactor,
	event telemetry.RequestEvent,
) (models.RequestLog, error) {
	completedAtMS, err := epochms.FromTime(event.CompletedAt)
	if err != nil {
		return models.RequestLog{}, fmt.Errorf("map request event completion time: %w", err)
	}
	event = normalizeModelObservation(event)
	if err := validateModelObservation(event); err != nil {
		return models.RequestLog{}, fmt.Errorf("map request event model consistency: %w", err)
	}
	if err := validateFrozenObservation(event); err != nil {
		return models.RequestLog{}, fmt.Errorf("map request event usage/pricing: %w", err)
	}

	receipt, err := canonicalPricingReceipt(event.Usage.Pricing, string(event.Usage.ChannelID))
	if err != nil {
		return models.RequestLog{}, fmt.Errorf("map request event pricing receipt: %w", err)
	}
	attempts := make([]models.RequestLogAttempt, 0, len(event.Attempts))
	seen := make(map[int]bool, len(event.Attempts))
	for _, attempt := range event.Attempts {
		if attempt.Sequence < 1 || seen[attempt.Sequence] {
			return models.RequestLog{}, fmt.Errorf("invalid or duplicate attempt sequence %d", attempt.Sequence)
		}
		seen[attempt.Sequence] = true
		if err := validateAttemptFeedback(attempt.Feedback); err != nil {
			return models.RequestLog{}, fmt.Errorf("map request event attempt %d feedback: %w", attempt.Sequence, err)
		}
		attemptCompletedAtMS := completedAtMS
		if !attempt.CompletedAt.IsZero() {
			attemptCompletedAtMS, err = epochms.FromTime(attempt.CompletedAt)
			if err != nil {
				return models.RequestLog{}, fmt.Errorf(
					"map request event attempt %d completion time: %w",
					attempt.Sequence,
					err,
				)
			}
		}
		attemptReceipt := models.JSON(nil)
		if attempt.Sequence == event.Usage.AttemptSequence {
			attemptReceipt = receipt
		} else if attempt.Usage.State == usage.StateComplete || attempt.Usage.State == usage.StatePartial {
			if attempt.Pricing.CostState == string(pricing.CostStatePriced) && attempt.Pricing.ReceiptJSON == "" {
				return models.RequestLog{}, fmt.Errorf("attempt %d billed pricing requires frozen receipt", attempt.Sequence)
			}
			observation := event
			observation.UpstreamModel = attempt.UpstreamModel
			observation.Usage = telemetry.UsageObservation{Result: attempt.Usage, GroupID: attempt.GroupID, ChannelID: attempt.ChannelID, CredentialID: attempt.CredentialID, AttemptSequence: attempt.Sequence, Pricing: attempt.Pricing}
			if err := validateFrozenObservation(observation); err != nil {
				return models.RequestLog{}, fmt.Errorf("attempt %d billed usage: %w", attempt.Sequence, err)
			}
			attemptReceipt, err = canonicalPricingReceipt(attempt.Pricing, string(attempt.ChannelID))
			if err != nil {
				return models.RequestLog{}, fmt.Errorf("attempt %d pricing receipt: %w", attempt.Sequence, err)
			}
		}
		attempts = append(attempts, models.RequestLogAttempt{
			RequestID:               event.RequestID,
			Sequence:                attempt.Sequence,
			CompletedAtMS:           attemptCompletedAtMS,
			GroupID:                 attempt.GroupID,
			GroupName:               redactIdentityValue(redactor, attempt.GroupName),
			ChannelID:               string(attempt.ChannelID),
			CredentialID:            attempt.CredentialID,
			Operation:               string(attempt.Operation),
			RouteMode:               string(attempt.RouteMode),
			UpstreamModel:           redactIdentityValue(redactor, projectModel(attempt.UpstreamModel)),
			UpstreamRequestID:       redactIdentityValue(redactor, projectModel(attempt.UpstreamRequestID)),
			DispatchState:           string(attempt.DispatchState),
			ResponseStarted:         attempt.ResponseStarted,
			UpstreamProtocol:        string(attempt.UpstreamProtocol),
			ReasoningMode:           attempt.Reasoning.Mode,
			ReasoningEffort:         attempt.Reasoning.Effort,
			ReasoningBudgetTokens:   attempt.Reasoning.BudgetTokens,
			StatusCode:              attempt.StatusCode,
			DurationMs:              attempt.DurationMs,
			FeedbackStatus:          string(attempt.Feedback.Status),
			FeedbackReason:          attempt.Feedback.Reason,
			ProviderFirstResponseMs: attempt.Feedback.FirstResponseMs,
			ProviderTokensPerSecond: attempt.Feedback.TokensPerSecond,
			FailureCategory:         string(attempt.FailureCategory),
			FailureOrigin:           string(attempt.FailureOrigin),
			FailureScope:            string(attempt.FailureScope),
			RetryDirective:          string(attempt.RetryDirective),
			Effect:                  string(attempt.Effect),
			RuleID:                  attempt.RuleID,
			Action:                  string(attempt.Action),
			WillRetry:               attempt.WillRetry,
			ErrorCode:               attempt.ErrorCode,
			ErrorSummary:            sanitizeSummary(redactor, attempt.ErrorSummary),
			Committed:               attempt.Committed,
			PricingReceipt:          attemptReceipt,
		})
	}

	result := event.Usage.Result
	pricingObservation := event.Usage.Pricing
	var thinkingTokens *int64
	if result.Tokens.ThinkingPresent {
		value := result.Tokens.Thinking
		thinkingTokens = &value
	}

	row := models.RequestLog{
		ID:                           event.RequestID,
		CompletedAtMS:                completedAtMS,
		AccessKeyID:                  event.AccessKeyID,
		GroupID:                      event.Usage.GroupID,
		ChannelID:                    string(event.Usage.ChannelID),
		CredentialID:                 event.Usage.CredentialID,
		Protocol:                     string(event.Protocol),
		Operation:                    string(event.Operation),
		ClientModel:                  redactIdentityValue(redactor, projectModel(event.ClientModel)),
		UpstreamModel:                redactIdentityValue(redactor, projectModel(event.UpstreamModel)),
		UpstreamReportedModel:        redactIdentityValue(redactor, projectModel(event.UpstreamReportedModel)),
		ModelConsistency:             string(event.ModelConsistency),
		Status:                       string(event.Status),
		StatusCode:                   event.StatusCode,
		Stream:                       event.Stream,
		FirstResponseMs:              event.FirstResponseMs,
		DurationMs:                   event.DurationMs,
		AttemptCount:                 len(attempts),
		ErrorCode:                    event.ErrorCode,
		ErrorSummary:                 sanitizeSummary(redactor, event.ErrorSummary),
		AffinityHit:                  event.AffinityHit,
		AffinityOutcome:              event.AffinityOutcome,
		AffinityFallbackReason:       event.AffinityFallbackReason,
		RetryStopReason:              event.RetryStopReason,
		DispatchReasonSummary:        event.DispatchReasonSummary,
		ResolvedAffinityCredentialID: event.ResolvedAffinityCredentialID,
		FirstAttemptCredentialID:     event.FirstAttemptCredentialID,
		AffinityHitAssignmentReached: event.AffinityHitAssignmentReached,
		ContinuityHit:                event.ContinuityHit,
		AffinityKey:                  projectAffinityKey(event.AffinityKey),
		AffinitySource:               projectAffinitySource(event.AffinitySource),
		AffinityState:                projectAffinityState(event.AffinityState),
		ReasoningMode:                event.Reasoning.Mode,
		ReasoningEffort:              event.Reasoning.Effort,
		ReasoningBudgetTokens:        event.Reasoning.BudgetTokens,
		UncachedInputTokens:          result.Tokens.UncachedInput,
		OutputTokens:                 result.Tokens.Output,
		ThinkingTokens:               thinkingTokens,

		CacheReadTokens:         result.Tokens.CacheRead,
		CacheWrite5MTokens:      result.Tokens.CacheWrite5M,
		CacheWrite1HTokens:      result.Tokens.CacheWrite1H,
		CacheWriteUnknownTokens: result.Tokens.CacheWriteUnknown,
		EstimatedCostNanoUSD:    pricingObservation.EstimatedCostNanoUSD,
		UsageState:              string(result.State),
		CostState:               pricingObservation.CostState,
		PricingCompleteness:     pricingObservation.PricingCompleteness,
		AttemptRows:             attempts,
	}
	// Request totals include all billed attempts, while the identity and final
	// receipt remain attributed to the terminal attempt. The existing journal
	// then persists/applies this request total exactly once.
	for _, attempt := range event.Attempts {
		if attempt.Sequence == event.Usage.AttemptSequence ||
			(attempt.Usage.State != usage.StateComplete && attempt.Usage.State != usage.StatePartial) {
			continue
		}
		if err := addBilledAttempt(&row, attempt); err != nil {
			return models.RequestLog{}, err
		}
	}
	return row, nil
}

func addBilledAttempt(row *models.RequestLog, attempt telemetry.Attempt) error {
	if row.ThinkingTokens != nil && attempt.Usage.Tokens.ThinkingPresent {
		added, ok := usage.CheckedAdd(*row.ThinkingTokens, attempt.Usage.Tokens.Thinking)
		if !ok {
			return fmt.Errorf("billed attempt thinking tokens overflow")
		}
		row.ThinkingTokens = &added
	}

	for _, pair := range []struct {
		target *int64
		value  int64
	}{
		{&row.UncachedInputTokens, attempt.Usage.Tokens.UncachedInput},
		{&row.OutputTokens, attempt.Usage.Tokens.Output},
		{&row.CacheReadTokens, attempt.Usage.Tokens.CacheRead},
		{&row.CacheWrite5MTokens, attempt.Usage.Tokens.CacheWrite5M},
		{&row.CacheWrite1HTokens, attempt.Usage.Tokens.CacheWrite1H},
		{&row.CacheWriteUnknownTokens, attempt.Usage.Tokens.CacheWriteUnknown},
		{&row.EstimatedCostNanoUSD, attempt.Pricing.EstimatedCostNanoUSD},
	} {
		value, ok := usage.CheckedAdd(*pair.target, pair.value)
		if !ok {
			return fmt.Errorf("billed attempt totals overflow")
		}
		*pair.target = value
	}
	if _, ok := usage.CheckedTotal(usage.Tokens{UncachedInput: row.UncachedInputTokens, Output: row.OutputTokens, CacheRead: row.CacheReadTokens, CacheWrite5M: row.CacheWrite5MTokens, CacheWrite1H: row.CacheWrite1HTokens, CacheWriteUnknown: row.CacheWriteUnknownTokens}); !ok {
		return fmt.Errorf("billed attempt token total overflows")
	}
	if row.ThinkingTokens != nil && *row.ThinkingTokens > row.OutputTokens {
		return fmt.Errorf("billed attempt thinking tokens exceed output")
	}
	if row.UsageState != string(usage.StateComplete) || attempt.Usage.State != usage.StateComplete {
		row.UsageState = string(usage.StatePartial)
	}
	if row.CostState == string(pricing.CostStatePriced) || attempt.Pricing.CostState == string(pricing.CostStatePriced) {
		if row.CostState != string(pricing.CostStatePriced) || attempt.Pricing.CostState != string(pricing.CostStatePriced) || row.PricingCompleteness != string(pricing.CompletenessComplete) || attempt.Pricing.PricingCompleteness != string(pricing.CompletenessComplete) {
			row.PricingCompleteness = string(pricing.CompletenessPartial)
		}
		row.CostState = string(pricing.CostStatePriced)
	} else {
		row.CostState = string(pricing.CostStateUnpriced)
		row.PricingCompleteness = string(pricing.CompletenessUnavailable)
	}
	return nil
}

func validateAttemptFeedback(feedback health.Feedback) error {
	if !feedback.Status.Valid() {
		return fmt.Errorf("invalid feedback status %q", feedback.Status)
	}
	if feedback.FirstResponseMs != nil && *feedback.FirstResponseMs < 0 {
		return fmt.Errorf("negative provider first response")
	}
	if feedback.TokensPerSecond != nil &&
		(math.IsNaN(*feedback.TokensPerSecond) || math.IsInf(*feedback.TokensPerSecond, 0) || *feedback.TokensPerSecond < 0) {
		return fmt.Errorf("invalid provider token rate")
	}
	switch feedback.Reason {
	case "", "upstream_failure", "first_response_slow", "output_rate_faulty", "output_rate_slow":
	default:
		return fmt.Errorf("invalid feedback reason %q", feedback.Reason)
	}
	if (feedback.Status == health.FeedbackStatusUnassessed && feedback.Reason != "") ||
		(feedback.Status == health.FeedbackStatusNormal && feedback.Reason != "") ||
		(feedback.Status == health.FeedbackStatusSlow && feedback.Reason != "output_rate_slow") ||
		(feedback.Status == health.FeedbackStatusFaulty && feedback.Reason == "output_rate_slow") {
		return fmt.Errorf("feedback status and reason do not match")
	}
	return nil
}

func normalizeModelObservation(event telemetry.RequestEvent) telemetry.RequestEvent {
	if event.Status != telemetry.RequestStatusSuccess || event.UpstreamModel == "" {
		event.UpstreamReportedModel = ""
		event.ModelConsistency = telemetry.ModelConsistencyNotApplicable
	}
	return event
}

func projectAffinityKey(value string) string {
	if !affinity.ValidDisplayKey(value) {
		return ""
	}
	return value
}

// projectAffinitySource 将 bounded telemetry source 映射到其持久化值。
// 缺失的观测被存储为显式零值，使读取者无需解释空字符串，且原始信号不会泄露。
func projectAffinitySource(source telemetry.AffinitySource) string {
	switch source {
	case telemetry.AffinitySourcePromptCacheKey:
		return AffinitySourcePromptCacheKey
	case telemetry.AffinitySourcePromptPrefix:
		return AffinitySourcePromptPrefix
	default:
		return AffinitySourceNone
	}
}

// projectAffinityState 将 bounded telemetry state 映射到其持久化值。
func projectAffinityState(state telemetry.AffinityState) string {
	switch state {
	case telemetry.AffinityStateCacheMiss:
		return AffinityStateCacheMiss
	case telemetry.AffinityStateHit:
		return AffinityStateHit
	case telemetry.AffinityStateGroupDisabled:
		return AffinityStateGroupDisabled
	case telemetry.AffinityStateTargetUnavailable:
		return AffinityStateTargetUnavailable
	case telemetry.AffinityStateCacheUnavailable:
		return AffinityStateCacheUnavailable
	default:
		return AffinityStateNoSignal
	}
}

// ValidAffinityKey reports whether a user-supplied request-log filter is canonical.
func ValidAffinityKey(value string) bool {
	return affinity.ValidDisplayKey(value)
}

// 非法历史值降级为空值，使其在 API 中呈现为 null。
func NormalizeAffinityKey(value string) string {
	return projectAffinityKey(value)
}

// NormalizeAffinityObservation 将存储的亲和观测映射到 bounded 持久化投影。
// 在 0013 迁移之前写入的行以及由其他进程写入的行可能携带空或未知值；
// 这些值被报告为安全的零值而非未验证的信号，因此原始 prompt_cache_key
// 材料永远不会到达 API 响应或 UI 投影。
func NormalizeAffinityObservation(source, state string) (string, string) {
	switch source {
	case AffinitySourcePromptCacheKey, AffinitySourcePromptPrefix:
	default:
		source = AffinitySourceNone
	}
	switch state {
	case AffinityStateCacheMiss, AffinityStateHit, AffinityStateGroupDisabled,
		AffinityStateTargetUnavailable, AffinityStateCacheUnavailable:
	default:
		state = AffinityStateNoSignal
	}
	return source, state
}

func validateModelObservation(event telemetry.RequestEvent) error {
	successfulModeledRequest := event.Status == telemetry.RequestStatusSuccess &&
		event.UpstreamModel != ""

	switch event.ModelConsistency {
	case telemetry.ModelConsistencyNotApplicable:
		if event.UpstreamReportedModel != "" {
			return fmt.Errorf("not-applicable observation must not carry a reported model")
		}
		if successfulModeledRequest {
			return fmt.Errorf("successful modeled request requires a model consistency result")
		}
	case telemetry.ModelConsistencyUnknown:
		if !successfulModeledRequest || event.UpstreamReportedModel != "" {
			return fmt.Errorf("unknown observation requires a successful modeled request without a reported model")
		}
	case telemetry.ModelConsistencyMatch:
		if !successfulModeledRequest || event.UpstreamReportedModel == "" ||
			event.UpstreamReportedModel != event.UpstreamModel {
			return fmt.Errorf("matching observation requires identical upstream and reported models")
		}
	case telemetry.ModelConsistencyMismatch:
		if !successfulModeledRequest || event.UpstreamReportedModel == "" ||
			event.UpstreamReportedModel == event.UpstreamModel {
			return fmt.Errorf("mismatching observation requires distinct upstream and reported models")
		}
	default:
		return fmt.Errorf("invalid model consistency state %q", event.ModelConsistency)
	}

	return nil
}

func canonicalPricingReceipt(
	observation telemetry.PricingObservation,
	channelID string,
) (models.JSON, error) {
	if observation.ReceiptJSON == "" {
		return nil, nil
	}
	var receipt pricing.Receipt
	if err := json.Unmarshal([]byte(observation.ReceiptJSON), &receipt); err != nil {
		return nil, fmt.Errorf("decode receipt: %w", err)
	}
	if err := pricing.ValidateReceipt(receipt); err != nil {
		return nil, err
	}
	if receipt.Rule != (pricing.ReceiptRule{
		ChannelID: channelID,
		ModelID:   observation.UpstreamModel,
	}) ||
		receipt.TotalNanoUSD != observation.EstimatedCostNanoUSD {
		return nil, fmt.Errorf("receipt does not match frozen pricing observation")
	}
	encoded, err := json.Marshal(receipt)
	if err != nil {
		return nil, fmt.Errorf("encode receipt: %w", err)
	}
	return models.JSON(encoded), nil
}

func validateFrozenObservation(event telemetry.RequestEvent) error {
	if event.DurationMs < 0 {
		return fmt.Errorf("negative request duration")
	}
	if event.FirstResponseMs != nil {
		if !event.Stream || *event.FirstResponseMs < 0 || *event.FirstResponseMs > event.DurationMs {
			return fmt.Errorf("invalid first response duration")
		}
	}
	result := event.Usage.Result
	for _, value := range [...]int64{
		result.Tokens.UncachedInput,
		result.Tokens.CacheRead,
		result.Tokens.CacheWrite5M,
		result.Tokens.CacheWrite1H,
		result.Tokens.CacheWriteUnknown,
		result.Tokens.Output,
	} {
		if value < 0 {
			return fmt.Errorf("negative usage token value")
		}
	}
	if _, ok := usage.CheckedTotal(result.Tokens); !ok {
		return fmt.Errorf("usage token total overflows int64")
	}
	if result.Tokens.ThinkingPresent && (result.Tokens.Thinking < 0 || result.Tokens.Thinking > result.Tokens.Output) {
		return fmt.Errorf("thinking tokens outside output")
	}

	pricingObservation := event.Usage.Pricing
	costState := pricing.CostState(pricingObservation.CostState)
	completeness := pricing.Completeness(pricingObservation.PricingCompleteness)
	if err := validateFrozenPricingState(
		result.State,
		costState,
		completeness,
		pricingObservation.EstimatedCostNanoUSD,
	); err != nil {
		return err
	}
	if pricingObservation.UpstreamModel != "" &&
		!validRawModel(pricingObservation.UpstreamModel) {
		return fmt.Errorf("invalid pricing upstream model")
	}
	if costState == pricing.CostStatePriced &&
		pricingObservation.UpstreamModel == "" {
		return fmt.Errorf("priced observation requires exact identity")
	}
	for _, attempt := range event.Attempts {
		if _, err := validatedAttemptObservation(attempt); err != nil {
			return err
		}
	}

	return validateUsageAttribution(event)
}

func validateUsageAttribution(event telemetry.RequestEvent) error {
	result := event.Usage.Result
	pricingObservation := event.Usage.Pricing
	usageCredentialID := event.Usage.CredentialID
	usageBound := event.Usage.GroupID != 0 || usageCredentialID != 0 ||
		event.Usage.ChannelID != "" ||
		event.Usage.AttemptSequence != 0
	if !usageBound {
		if result.State != usage.StateNotApplicable {
			return fmt.Errorf("billable usage requires attempt attribution")
		}
		if pricingObservation.UpstreamModel != "" {
			return fmt.Errorf("unbound no-model usage must not carry pricing identity")
		}
		return nil
	}
	if event.Usage.GroupID == 0 || usageCredentialID == 0 || event.Usage.AttemptSequence < 1 {
		return fmt.Errorf("partial usage attribution")
	}
	if !validChannelID(string(event.Usage.ChannelID)) {
		return fmt.Errorf("invalid usage channel ID")
	}

	matchingAttempts := 0
	boundModel := ""
	for _, attempt := range event.Attempts {
		attemptCredentialID, err := validatedAttemptObservation(attempt)
		if err != nil {
			return err
		}
		if attempt.Sequence == event.Usage.AttemptSequence &&
			attempt.GroupID == event.Usage.GroupID &&
			attempt.ChannelID == event.Usage.ChannelID &&
			attemptCredentialID == usageCredentialID {
			matchingAttempts++
			boundModel = attempt.UpstreamModel
		}
	}
	if matchingAttempts != 1 {
		return fmt.Errorf("usage attribution must match exactly one attempt")
	}
	if !validRawModelOrEmpty(boundModel) || !validRawModelOrEmpty(event.UpstreamModel) {
		return fmt.Errorf("invalid selected upstream model")
	}
	if event.UpstreamModel != boundModel ||
		pricingObservation.UpstreamModel != boundModel {
		return fmt.Errorf("inconsistent bound upstream model")
	}
	return nil
}

func validatedAttemptObservation(attempt telemetry.Attempt) (uint, error) {
	credentialID := attempt.CredentialID
	if (credentialID == 0) != (attempt.ChannelID == "") {
		return 0, fmt.Errorf("invalid attempt %d identity", attempt.Sequence)
	}
	if !validRawModelOrEmpty(attempt.UpstreamRequestID) {
		return 0, fmt.Errorf("invalid attempt %d upstream request ID", attempt.Sequence)
	}
	if (credentialID != 0 || attempt.ChannelID != "") &&
		(!validChannelID(string(attempt.ChannelID)) || !attempt.Operation.Valid() ||
			!attempt.RouteMode.Valid() || !attempt.DispatchState.Valid()) {
		return 0, fmt.Errorf("invalid attempt %d execution observation", attempt.Sequence)
	}
	if attempt.UpstreamProtocol != "" && !attempt.UpstreamProtocol.Valid() {
		return 0, fmt.Errorf("invalid attempt %d upstream protocol", attempt.Sequence)
	}
	return credentialID, nil
}

func validChannelID(channelID string) bool {
	return channelID != "" && len(channelID) <= 64 && validRawModel(channelID)
}

func validateFrozenPricingState(
	usageState usage.State,
	costState pricing.CostState,
	completeness pricing.Completeness,
	estimatedCostNanoUSD int64,
) error {
	if estimatedCostNanoUSD < 0 {
		return fmt.Errorf("invalid estimated cost")
	}
	switch usageState {
	case usage.StateNotApplicable:
		if costState != pricing.CostStateNotApplicable ||
			completeness != pricing.CompletenessNotApplicable ||
			estimatedCostNanoUSD != 0 {
			return fmt.Errorf("invalid not-applicable pricing observation")
		}
	case usage.StateMissing:
		if costState != pricing.CostStateUnpriced ||
			completeness != pricing.CompletenessUnavailable ||
			estimatedCostNanoUSD != 0 {
			return fmt.Errorf("invalid missing-usage pricing observation")
		}
	case usage.StateComplete, usage.StatePartial:
		switch costState {
		case pricing.CostStateUnpriced:
			if completeness != pricing.CompletenessUnavailable || estimatedCostNanoUSD != 0 {
				return fmt.Errorf("invalid unpriced pricing observation")
			}
		case pricing.CostStatePriced:
			if completeness != pricing.CompletenessComplete &&
				completeness != pricing.CompletenessPartial {
				return fmt.Errorf("invalid priced completeness")
			}
		default:
			return fmt.Errorf("invalid billable cost state")
		}
	default:
		return fmt.Errorf("invalid usage state")
	}
	return nil
}

func validRawModelOrEmpty(model string) bool {
	return model == "" || validRawModel(model)
}

func validRawModel(model string) bool {
	if len(model) > maxModelBytes || !utf8.ValidString(model) ||
		strings.ToValidUTF8(model, "\uFFFD") != model ||
		strings.TrimSpace(model) != model {
		return false
	}
	for _, value := range model {
		if unicode.IsControl(value) {
			return false
		}
	}
	return true
}

func redactIdentityValue(redactor *redact.Redactor, value string) string {
	if redactor == nil {
		return value
	}
	return redactor.String(value)
}

func projectModel(model string) string {
	model = strings.ToValidUTF8(model, "\uFFFD")
	if len(model) <= maxModelBytes {
		return model
	}

	prefixBytes := maxModelBytes - len(truncatedMarker)
	for prefixBytes > 0 && !utf8.ValidString(model[:prefixBytes]) {
		prefixBytes--
	}
	return model[:prefixBytes] + truncatedMarker
}

func sanitizeSummary(redactor *redact.Redactor, summary string) string {
	return sanitizeSummaryLimit(redactor, summary, maxSummaryBytes)
}

func sanitizeSummaryLimit(
	redactor *redact.Redactor,
	summary string,
	limit int,
) string {
	summary = strings.ToValidUTF8(summary, "\uFFFD")
	summary = strings.Join(strings.Fields(summary), " ")
	if redactor != nil {
		summary = redactor.String(summary)
	}
	if len(summary) <= limit {
		return summary
	}

	prefixBytes := limit - len(truncatedMarker)
	for prefixBytes > 0 && !utf8.ValidString(summary[:prefixBytes]) {
		prefixBytes--
	}
	return summary[:prefixBytes] + truncatedMarker
}
