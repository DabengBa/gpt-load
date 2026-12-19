package gateway

import (
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/pricing"
	"gpt-load/internal/reasoning"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
	"net/http"
	"strings"
	"time"
)

func (recorder *requestRecorder) setClientModel(model string) {
	if recorder != nil {
		recorder.clientModel = model
	}
}

func (recorder *requestRecorder) setOperation(operation execution.Operation) {
	if recorder != nil {
		recorder.operation = operation
	}
}

func (recorder *requestRecorder) setStream(stream bool) {
	if recorder != nil {
		recorder.stream = stream
	}
}

func (recorder *requestRecorder) setReasoning(config reasoning.Config) {
	if recorder == nil {
		return
	}
	if config.BudgetTokens != nil {
		budget := *config.BudgetTokens
		config.BudgetTokens = &budget
	}
	recorder.reasoning = config
}

func (recorder *requestRecorder) recordFirstResponse() {
	if recorder == nil || !recorder.stream || recorder.firstResponseMs != nil || recorder.now == nil {
		return
	}
	duration := recorder.now().Sub(recorder.startedAt)
	if duration < 0 {
		duration = 0
	}
	value := duration.Milliseconds()
	recorder.firstResponseMs = &value
}

func (recorder *requestRecorder) setUsageApplicable(applicable bool) {
	if recorder != nil {
		recorder.usageApplicable = applicable
	}
}

func (recorder *requestRecorder) setPricingMode(mode pricing.Mode) {
	if recorder != nil {
		recorder.requestedPricingMode = mode
	}
}

func (recorder *requestRecorder) setUsageDiagnostics(diagnostics usage.Diagnostics) {
	if recorder != nil {
		recorder.usageDiagnostics.Merge(diagnostics)
	}
}

func (recorder *requestRecorder) beforeForward() time.Time {
	if recorder == nil || recorder.now == nil {
		return time.Time{}
	}
	if recorder.pendingRetry >= 0 && recorder.pendingRetry < len(recorder.attempts) {
		recorder.attempts[recorder.pendingRetry].WillRetry = true
		recorder.pendingRetry = -1
	}
	return recorder.now()
}

func (recorder *requestRecorder) recordAttempt(
	selection scheduler.Selection,
	credentialSecrets []string,
	result UpstreamResult,
	decision health.Decision,
	startedAt time.Time,
	completedAt time.Time,
) int {
	if recorder == nil {
		return -1
	}
	rules := state.HeaderRules{}
	if result.HasResponse() && !result.ProviderErrorBeforeCommit {
		rules = selection.Group.HeaderRules
	}
	summarySecrets := resolvedErrorSummarySecretValues(
		"",
		rules,
		credentialSecrets...,
	)
	return recorder.appendDecisionAttempt(
		selection,
		result,
		decision,
		upstreamErrorCode(result, decision.Category),
		sanitizeErrorSummary(recorder.redactor, result.ErrorSummary, summarySecrets...),
		startedAt,
		completedAt,
	)
}

func (recorder *requestRecorder) recordStreamAttempt(
	selection scheduler.Selection,
	credentialSecrets []string,
	result UpstreamResult,
	decision health.Decision,
	startedAt time.Time,
	completedAt time.Time,
) int {
	if recorder == nil {
		return -1
	}
	providerSummary := ""
	if result.Stream.EndReason == StreamEndUpstreamFailure {
		providerSummary = strings.TrimSpace(result.ErrorSummary)
	}
	rules := state.HeaderRules{}
	if result.Stream.EndReason == StreamEndSSEError ||
		(result.Stream.EndReason == StreamEndUpstreamFailure && providerSummary != "") {
		// 上游回显的报文可能包含分组自定义 header 的值；只要摘要取自上游报文，就必须
		// 并入同一次选中的 HeaderRules secret 再脱敏。
		rules = selection.Group.HeaderRules
	}
	errorCode := streamErrorCode(result.Stream.EndReason)
	summary := result.Stream.ErrorSummary
	if result.Stream.EndReason == StreamEndUpstreamFailure {
		// 这次的 attempt 没有流级终止观测：上游错误才是更精确的错误码。该终止观测由网关
		// 在上游失败且未释放任何 payload 时合成，其摘要恒为固定分类文案；执行层保留的
		// 供应商短摘要只在 result.ErrorSummary 上，不能在这里丢掉。
		errorCode = upstreamErrorCode(result, decision.Category)
		if providerSummary != "" {
			summary = providerSummary
		}
	}
	summarySecrets := resolvedErrorSummarySecretValues(
		"",
		rules,
		credentialSecrets...,
	)
	return recorder.appendDecisionAttempt(
		selection,
		result,
		decision,
		errorCode,
		sanitizeErrorSummary(
			recorder.redactor,
			summary,
			summarySecrets...,
		),
		startedAt,
		completedAt,
	)
}

func (recorder *requestRecorder) appendDecisionAttempt(
	selection scheduler.Selection,
	result UpstreamResult,
	decision health.Decision,
	errorCode string,
	errorSummary string,
	startedAt time.Time,
	completedAt time.Time,
) int {
	if recorder == nil {
		return -1
	}
	duration := completedAt.Sub(startedAt)
	if duration < 0 {
		duration = 0
	}
	attempt := telemetry.Attempt{
		Sequence:           len(recorder.attempts) + 1,
		CompletedAt:        completedAt,
		GroupID:            selection.GroupID,
		GroupName:          selection.Group.Name,
		ChannelID:          selection.ChannelID,
		CredentialID:       selection.CredentialID,
		Operation:          recorder.operation,
		RouteMode:          selection.RouteMode,
		UpstreamModel:      optionalModelValue(selection.UpstreamModelID),
		UpstreamRequestID:  result.UpstreamRequestID,
		DispatchState:      result.DispatchState,
		ResponseStarted:    result.ResponseStarted,
		UpstreamProtocol:   result.UpstreamProtocol,
		Reasoning:          result.AppliedReasoning.Clone(),
		StatusCode:         result.StatusCode,
		DurationMs:         duration.Milliseconds(),
		FailureCategory:    telemetry.FailureCategoryFromHealth(decision.Category),
		FailureOrigin:      decision.Origin,
		FailureScope:       decision.Scope,
		RetryDirective:     telemetry.RetryDirective(decision.Retry),
		Effect:             telemetry.Effect(decision.Effect),
		RuleID:             string(decision.RuleID),
		Action:             telemetryAction(decision),
		ErrorCode:          errorCode,
		ErrorSummary:       errorSummary,
		Committed:          result.Committed,
		HTTPCommitted:      result.HTTPCommitted,
		PayloadReleased:    result.PayloadReleased,
		ClientVisibleBytes: result.ClientVisibleBytes,
		BufferedPeakBytes:  result.BufferedPeakBytes,
		BufferedSpilled:    result.BufferedSpilled,
		BufferedStream:     result.BufferedStream,
		Usage:              result.Usage,
		Feedback:           result.Feedback,
	}
	if attempt.ErrorCode != "" && attempt.ErrorSummary == "" {
		attempt.ErrorSummary = fixedErrorSummary(attempt.ErrorCode)
	}
	if !result.PayloadReleaseStartedAt.IsZero() {
		attempt.PayloadReleaseStartedMs = maxInt64(0, result.PayloadReleaseStartedAt.Sub(recorder.startedAt).Milliseconds())
	}

	if len(recorder.attempts) == 0 {
		recorder.firstAttemptCredentialID = attempt.CredentialID
	}
	recorder.attempts = append(recorder.attempts, attempt)
	frozen := frozenAttemptPricing{}
	if recorder.pricingPending {
		frozen = recorder.pendingPricing
	}
	recorder.attemptPricing = append(recorder.attemptPricing, frozen)
	recorder.pendingPricing = frozenAttemptPricing{}
	recorder.pricingPending = false
	if reportedUsage(result.Usage) {
		previous := recorder.usage
		recorder.bindUsage(len(recorder.attempts)-1, result.Usage, true)
		recorder.usage = previous
	}
	return len(recorder.attempts) - 1
}

func (recorder *requestRecorder) retryIfAnotherForward(index int) {
	if recorder != nil && index >= 0 && index < len(recorder.attempts) {
		recorder.pendingRetry = index
	}
}

func (recorder *requestRecorder) setRetryStopReason(value string) {
	if recorder == nil {
		return
	}
	recorder.retryStopReason = value
}

func (recorder *requestRecorder) setDispatchReasonSummary(value string) {
	if recorder == nil || value == "" {
		return
	}
	recorder.dispatchReasonSummary = value
}

func (recorder *requestRecorder) completeReason(value reason) {
	if recorder == nil {
		return
	}
	summary := value.Message
	if value == reasonNoCandidate {
		// 候选耗尽只是缓冲回退的兜底结论；前面 attempt 已经保存的安全供应商短摘要
		// 不能被这句泛化文案覆盖。
		if providerSummary := recorder.newestProviderAttemptSummary(); providerSummary != "" {
			summary = providerSummary
		}
	}
	recorder.outcome = requestOutcome{
		status: telemetry.RequestStatusError, statusCode: value.Status,
		errorCode: value.Code, errorSummary: summary,
	}
	if len(recorder.attempts) > 0 {
		index := len(recorder.attempts) - 1
		recorder.outcome.upstreamModel = recorder.attempts[index].UpstreamModel
		recorder.bindFailedAttemptUsage(index)
	}
}

// newestProviderAttemptSummary returns the most recent attempt summary that is
// not a gateway fixed classification text. Attempt summaries are sanitized when
// they are recorded, so reusing one keeps redaction, flattening and truncation
// on the server.
func (recorder *requestRecorder) newestProviderAttemptSummary() string {
	if recorder == nil {
		return ""
	}
	for index := len(recorder.attempts) - 1; index >= 0; index-- {
		summary := recorder.attempts[index].ErrorSummary
		if summary != "" && !isFixedErrorSummary(summary) {
			return summary
		}
	}
	return ""
}

func (recorder *requestRecorder) completeStream(
	result UpstreamResult,
	upstreamModel string,
	attemptIndex int,
) {
	if recorder == nil {
		return
	}
	code := streamErrorCode(result.Stream.EndReason)
	summary := result.Stream.ErrorSummary
	if attemptIndex >= 0 && attemptIndex < len(recorder.attempts) {
		summary = recorder.attempts[attemptIndex].ErrorSummary
	}
	if code != "" && summary == "" {
		summary = fixedErrorSummary(code)
	}
	outcome := requestOutcome{
		statusCode:            result.StatusCode,
		errorCode:             code,
		errorSummary:          summary,
		upstreamModel:         upstreamModel,
		upstreamReportedModel: result.UpstreamReportedModel,
		responseModelObserved: result.ResponseModelObserved,
		responseModelMismatch: result.ResponseModelMismatch,
	}
	switch result.Stream.EndReason {
	case StreamEndCleanEOF:
		outcome.status = telemetry.RequestStatusSuccess
	case StreamEndSSEError, StreamEndUpstreamFailure, StreamEndContentFilter:
		outcome.status = telemetry.RequestStatusError
	case StreamEndClientCanceled, StreamEndServerShutdown:
		outcome.status = telemetry.RequestStatusCanceled
	default:
		outcome.status = telemetry.RequestStatusIncomplete
	}
	recorder.outcome = outcome
	recorder.bindUsage(attemptIndex, result.Usage, true)
}

func isSuccessfulUnaryResult(result UpstreamResult) bool {
	return result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices &&
		(result.ExecutionError == nil || !isUpstreamDiagnosticErrorCode(result.ExecutionError.Code))
}

func (recorder *requestRecorder) completeProviderError(
	result UpstreamResult,
	upstreamModel string,
	attemptIndex int,
) {
	if recorder == nil {
		return
	}
	summary := reasonUpstreamProtocol.Message
	if attemptIndex >= 0 && attemptIndex < len(recorder.attempts) && recorder.attempts[attemptIndex].ErrorSummary != "" {
		summary = recorder.attempts[attemptIndex].ErrorSummary
	}
	recorder.outcome = requestOutcome{
		status:        telemetry.RequestStatusError,
		statusCode:    reasonUpstreamProtocol.Status,
		errorCode:     reasonUpstreamProtocol.Code,
		errorSummary:  summary,
		upstreamModel: upstreamModel,
	}
	recorder.bindUsage(
		attemptIndex,
		result.Usage,
		true,
	)
}
