package health

import (
	"math/rand/v2"
	"net/http"
	"strings"
	"time"

	"gpt-load/internal/execution"
	"gpt-load/internal/state"
)

func constrainOperationReplay(
	result Decision,
	attempt ExecutionAttempt,
	decisionContext DecisionContext,
) Decision {
	if result.Retry == RetryNone ||
		attempt.DispatchState != execution.DispatchMaybeSent ||
		decisionContext.Operation.ReplayPolicy() != execution.ReplayPolicyRequireRejectedBeforeProcessing {
		return result
	}
	if statusCode := attempt.statusCode(); statusCode >= http.StatusBadRequest &&
		statusCode < http.StatusInternalServerError {
		return result
	}
	if attempt.Evidence != nil &&
		attempt.Evidence.ReplaySafety == execution.ReplaySafetyRejectedBeforeProcessing {
		return result
	}
	result.Retry = RetryNone
	result.RuleID = "safety.operation_replay_unsafe"
	return result
}

func ambiguousRuleID(evidence *execution.ErrorEvidence) RuleID {
	if evidence == nil {
		return "fallback.ambiguous"
	}
	switch evidence.Code {
	case "upstream_sse_error":
		return "stream.provider_error"
	case "upstream_stream_terminated":
		return "stream.upstream_terminated"
	case "upstream_protocol_error":
		return "stream.protocol_error"
	case "upstream_stream_idle_timeout":
		return "stream.idle_timeout"
	case "upstream_response_incomplete":
		return "stream.provider_incomplete"
	default:
		return "fallback.ambiguous"
	}
}

// retryableUpstreamStatus reports whether an upstream status permits a candidate switch:
// any client or server error response is eligible when the request has not
// released payload; 1xx and 2xx statuses are not status-only failures.
func retryableUpstreamStatus(statusCode int) bool {
	return statusCode >= http.StatusInternalServerError && statusCode < 600
}

func jitterCooldown(now, until time.Time) time.Time {
	delay := until.Sub(now)
	if delay <= 0 {
		return until
	}
	return until.Add(time.Duration(rand.Int64N(max(int64(delay/10), 1))) + 1)
}

func normalizeDecisionContext(value DecisionContext) DecisionContext {
	if value.DefaultRateLimitCooldown <= 0 {
		value.DefaultRateLimitCooldown = time.Minute
	}
	// billing 冷却必须带截止时间（Decision.Validate）。未注入时使用系统熔断释放
	// 参数的出厂默认值，保持「与黑名单释放共用同一参数」，不退到限流冷却。
	if value.BillingCooldown <= 0 {
		value.BillingCooldown = time.Duration(state.DefaultRuntimeSettings().BlacklistReleaseSeconds) * time.Second
	}
	return value
}

func decision(
	category FailureCategory,
	origin execution.ErrorOrigin,
	scope execution.ErrorScope,
	retry RetryDirective,
	effect Effect,
	ruleID RuleID,
) Decision {
	return Decision{
		Category: category,
		Origin:   origin,
		Scope:    scope,
		Retry:    retry,
		Effect:   effect,
		RuleID:   ruleID,
	}
}

func rateLimitDecision(attempt ExecutionAttempt, decisionContext DecisionContext) Decision {
	scope := attempt.Evidence.ScopeHint
	retry := retryUnlessExplicitlyUnknown(attempt.Evidence)
	if scope == execution.ErrorScopeRequest || scope == execution.ErrorScopeModel {
		return decision(
			FailureCategoryRateLimited,
			originForEvidence(attempt.Evidence),
			scope,
			RetryNone,
			EffectNone,
			"rate_limit.scoped",
		)
	}
	effect := EffectCooldownCredential
	ruleID := RuleID("legacy.http_429_credential_cooldown")
	if scope == execution.ErrorScopeCredential {
		ruleID = "rate_limit.credential.default_cooldown"
	}
	result := decision(
		FailureCategoryRateLimited,
		originForEvidence(attempt.Evidence),
		scope,
		retry,
		effect,
		ruleID,
	)
	header := attempt.Header
	if len(header) == 0 {
		header = attempt.Evidence.Header
	}
	if until, ok := ParseRateLimitReset(header, attempt.Now); ok {
		result.CooldownUntil = jitterCooldown(attempt.Now, until)
		result.RuleID = "rate_limit.reset_header"
		return result
	}
	if attempt.Evidence.RetryAfter > 0 && attempt.Evidence.RetryAfter <= maxRateLimitResetDelay {
		result.CooldownUntil = jitterCooldown(attempt.Now, attempt.Now.Add(attempt.Evidence.RetryAfter))
		result.RuleID = "rate_limit.retry_after"
		return result
	}
	result.CooldownUntil = jitterCooldown(attempt.Now, attempt.Now.Add(decisionContext.DefaultRateLimitCooldown))
	return result
}

func authenticationDecision(attempt ExecutionAttempt, decisionContext DecisionContext) Decision {
	hint := attempt.Evidence.Hint
	if attempt.DispatchState == execution.DispatchMaybeSent &&
		attempt.Evidence.ReplaySafety != execution.ReplaySafetyRejectedBeforeProcessing {
		return decision(
			FailureCategoryAuthenticationRequired,
			execution.ErrorOriginUpstream,
			execution.ErrorScopeCredential,
			RetryNone,
			EffectNone,
			"auth.replay_unsafe",
		)
	}
	if hint == execution.FailureHintRefreshRequired {
		return decision(
			FailureCategoryAuthenticationRequired,
			execution.ErrorOriginUpstream,
			execution.ErrorScopeCredential,
			RetryNextCandidate,
			EffectNone,
			"auth.refresh_unavailable",
		)
	}
	return decision(
		FailureCategoryAuthenticationRequired,
		execution.ErrorOriginUpstream,
		execution.ErrorScopeCredential,
		RetryNextCandidate,
		EffectNone,
		"auth.reauthorization_required",
	)
}

func constrainCommittedDecision(result Decision, attempt ExecutionAttempt) Decision {
	if attempt.BufferedStream && attempt.HTTPCommitted && !attempt.PayloadReleased &&
		attempt.ClientVisibleBytes > 0 {
		// A heartbeat commits HTTP but does not expose provider payload. Keep the
		// explicit buffered retry decision instead of treating Committed as final.
		return result
	}
	if !attempt.DownstreamCommitted && !attempt.PayloadReleased {
		return result
	}
	originalRetry := result.Retry
	originalEffect := result.Effect
	result.Retry = RetryNone
	switch result.Effect {
	case EffectCooldownCredential, EffectRecordCredentialFailure:
		if !trustedCommittedCredentialEffect(result, attempt.Evidence) {
			result.Effect = EffectNone
			result.CooldownUntil = time.Time{}
		}
	default:
		result.Effect = EffectNone
		result.CooldownUntil = time.Time{}
	}
	if result.Category == FailureCategoryRateLimited && result.Effect == EffectCooldownCredential {
		result.RuleID = "rate_limit.credential.committed"
	} else if originalRetry != result.Retry || originalEffect != result.Effect {
		result.RuleID = "safety.committed"
	}
	return result
}

func trustedCommittedCredentialEffect(
	result Decision,
	evidence *execution.ErrorEvidence,
) bool {
	if evidence == nil || result.Scope != execution.ErrorScopeCredential {
		return false
	}
	if evidence.ScopeHint == execution.ErrorScopeCredential {
		return true
	}
	return result.Effect == EffectRecordCredentialFailure &&
		evidence.Hint == execution.FailureHintInvalidCredential
}

func retryUnlessExplicitlyUnknown(evidence *execution.ErrorEvidence) RetryDirective {
	if evidence != nil && evidence.ReplaySafety == execution.ReplaySafetyUnknown {
		return RetryNone
	}
	return RetryNextCandidate
}

func requestMayReplayAfterResponse(value DecisionContext) bool {
	if strings.EqualFold(value.Method, http.MethodGet) || strings.EqualFold(value.Method, http.MethodHead) {
		return true
	}
	switch value.Operation {
	case execution.OperationResponsesRetrieve,
		execution.OperationResponsesInputItems,
		execution.OperationResponsesInputTokens,
		execution.OperationCountTokens,
		execution.OperationListModels:
		return true
	default:
		return false
	}
}

func originForEvidence(evidence *execution.ErrorEvidence) execution.ErrorOrigin {
	if evidence == nil {
		return ""
	}
	if evidence.OriginHint != "" {
		return evidence.OriginHint
	}
	switch evidence.Kind {
	case execution.ErrorKindTransport,
		execution.ErrorKindTimeout,
		execution.ErrorKindHTTP,
		execution.ErrorKindProvider:
		return execution.ErrorOriginUpstream
	case execution.ErrorKindCanceled:
		return execution.ErrorOriginDownstream
	case execution.ErrorKindConversionUnsupported,
		execution.ErrorKindInternal:
		return execution.ErrorOriginInternal
	case execution.ErrorKindInvalidRequest:
		return execution.ErrorOriginClient
	default:
		return ""
	}
}

func originForDispatch(dispatch execution.DispatchState) execution.ErrorOrigin {
	if dispatch == execution.DispatchLocal {
		return execution.ErrorOriginInternal
	}
	if dispatch == execution.DispatchMaybeSent || dispatch == execution.DispatchNotSent {
		return execution.ErrorOriginUpstream
	}
	return ""
}

func scopeOrDefault(value, fallback execution.ErrorScope) execution.ErrorScope {
	if value != "" {
		return value
	}
	return fallback
}

func isSuccessStatus(statusCode int) bool {
	return statusCode >= http.StatusOK && statusCode < http.StatusMultipleChoices
}

func containsAny(value string, markers ...string) bool {
	for _, marker := range markers {
		if strings.Contains(value, marker) {
			return true
		}
	}
	return false
}
