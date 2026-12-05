package health

import (
	"net/http"
	"strings"
	"time"

	"gpt-load/internal/execution"
)

func refreshTemporarilyUnavailableDecision(attempt ExecutionAttempt, decisionContext DecisionContext) Decision {
	category := FailureCategoryUpstreamHostError
	ruleID := RuleID("auth.refresh_temporarily_unavailable")
	if attempt.Evidence.StatusCode == http.StatusTooManyRequests {
		category = FailureCategoryRateLimited
		ruleID = "auth.refresh_rate_limited"
	}
	cooldown := decisionContext.DefaultRateLimitCooldown
	if cooldown <= 0 {
		cooldown = time.Minute
	}
	if attempt.Evidence.RetryAfter > 0 {
		cooldown = attempt.Evidence.RetryAfter
	}
	result := decision(
		category,
		execution.ErrorOriginUpstream,
		execution.ErrorScopeCredential,
		RetryNextCandidate,
		EffectCooldownCredential,
		ruleID,
	)
	result.CooldownUntil = attempt.Now.Add(cooldown)
	return result
}

func candidatePreparationDecision(evidence *execution.ErrorEvidence) (Decision, bool) {
	if evidence == nil || evidence.OriginHint != execution.ErrorOriginInternal {
		return Decision{}, false
	}
	effect := EffectNone
	switch evidence.Code {
	case "credential_decrypt_failed",
		"credential_normalization_failed":
		if evidence.ScopeHint != execution.ErrorScopeCredential {
			return Decision{}, false
		}
	case "group_proxy_prepare_failed":
		if evidence.ScopeHint != execution.ErrorScopeGroup {
			return Decision{}, false
		}
		effect = EffectSkipGroup
	default:
		return Decision{}, false
	}
	return decision(
		FailureCategoryAmbiguous,
		execution.ErrorOriginInternal,
		evidence.ScopeHint,
		RetryNextCandidate,
		effect,
		RuleID("candidate.")+RuleID(evidence.Code),
	), true
}

func (attempt ExecutionAttempt) ResponseStarted() bool {
	return attempt.StatusCode != 0 || attempt.Evidence != nil && attempt.Evidence.StatusCode != 0
}

// statusCode resolves the upstream HTTP status of one attempt, preferring the
// status the gateway recorded over the one carried by the evidence.
func (attempt ExecutionAttempt) statusCode() int {
	if attempt.StatusCode != 0 {
		return attempt.StatusCode
	}
	if attempt.Evidence != nil {
		return attempt.Evidence.StatusCode
	}
	return 0
}

func classifyExecutionEvidence(attempt ExecutionAttempt) FailureCategory {
	statusCode := attempt.statusCode()
	markers := ""
	var signalValues []string
	if attempt.Evidence != nil {
		if statusCode == http.StatusUnauthorized && attempt.Evidence.ReplaySafety == execution.ReplaySafetyUnknown &&
			attempt.Evidence.Hint == "" {
			return FailureCategoryAmbiguous
		}
		if structuredUnsupportedModelClientError(statusCode, attempt.Evidence) {
			return FailureCategoryClientError
		}
		switch attempt.Evidence.Hint {
		case execution.FailureHintInsufficientBalance:
			return FailureCategoryBilling
		case execution.FailureHintInvalidCredential:
			return FailureCategoryInvalidKey
		case execution.FailureHintRefreshRequired,
			execution.FailureHintReauthorizationRequired:
			return FailureCategoryAuthenticationRequired
		case execution.FailureHintRateLimited:
			return FailureCategoryRateLimited
		case execution.FailureHintRequestRejected:
			return FailureCategoryClientError
		case execution.FailureHintCandidateUnavailable:
			return FailureCategoryModelUnavailable
		case execution.FailureHintModelUnavailable:
			return FailureCategoryModelUnavailable
		case execution.FailureHintHostError:
			return FailureCategoryUpstreamHostError
		}
		signalValues = []string{attempt.Evidence.Type, attempt.Evidence.Code}
		// A structured provider event identifies its failure shape independently
		// of the human-facing message. Keep summaries as a fallback signal only
		// for legacy evidence that has no type or code, so adding diagnostics
		// cannot change retry or credential-health decisions.
		if !strings.EqualFold(attempt.Evidence.Type, "response.failed") {
			signalValues = append(signalValues, attempt.Evidence.Summary)
		}
		markers = strings.ToLower(strings.Join(signalValues, " "))
	}

	switch {
	case execution.InsufficientBalanceSignal(statusCode, signalValues...):
		return FailureCategoryBilling
	case statusCode == http.StatusTooManyRequests || containsAny(markers,
		"rate_limit", "rate limit", "too_many_requests", "quota_exceeded",
		"resource_exhausted", "throttl"):
		return FailureCategoryRateLimited
	case statusCode == http.StatusUnauthorized:
		return FailureCategoryInvalidKey
	case containsAny(markers,
		"model_not_found", "model not found", "model_not_available",
		"model unavailable", "deployment_not_found", "unsupported_model",
		"model_access_denied", "model permission denied", "model not authorized"):
		return FailureCategoryModelUnavailable
	case containsAny(markers,
		"invalid_api_key", "api_key_invalid", "authentication_error",
		"authentication failed", "invalid credential", "api key not valid"):
		return FailureCategoryInvalidKey
	case statusCode >= http.StatusInternalServerError && statusCode <= 599:
		return FailureCategoryUpstreamHostError
	case statusCode >= http.StatusBadRequest && statusCode <= 499:
		return FailureCategoryClientError
	case attempt.Evidence != nil && attempt.Evidence.Kind == execution.ErrorKindInvalidRequest:
		return FailureCategoryClientError
	default:
		return FailureCategoryAmbiguous
	}
}

func structuredUnsupportedModelClientError(statusCode int, evidence *execution.ErrorEvidence) bool {
	if evidence == nil || statusCode != http.StatusBadRequest {
		return false
	}
	for _, value := range []string{evidence.Type, evidence.Code} {
		normalized := strings.ToLower(strings.TrimSpace(value))
		if normalized == "unsupported_model" || normalized == "unsupported-model" {
			return true
		}
	}
	return false
}

func decisionForExecutionCategory(
	category FailureCategory,
	attempt ExecutionAttempt,
	decisionContext DecisionContext,
) Decision {
	if transientCapacity, ok := transientCapacityDecision(attempt); ok {
		return transientCapacity
	}
	origin := originForEvidence(attempt.Evidence)
	scope := attempt.Evidence.ScopeHint
	if attempt.Evidence != nil && attempt.Evidence.Hint == execution.FailureHintCandidateUnavailable {
		if attempt.Evidence.ReplaySafety == execution.ReplaySafetyUnknown {
			return decision(category, origin, scope, RetryNone, EffectNone, "safety.replay_unknown")
		}
		return decision(
			category,
			origin,
			scopeOrDefault(scope, execution.ErrorScopeModel),
			RetryNextCandidate,
			EffectNone,
			"candidate.unavailable",
		)
	}
	switch category {
	case FailureCategoryBilling:
		result := decision(
			category,
			origin,
			scopeOrDefault(scope, execution.ErrorScopeCredential),
			retryUnlessExplicitlyUnknown(attempt.Evidence),
			EffectCooldownCredential,
			"billing.insufficient_balance",
		)
		result.CooldownUntil = attempt.Now.Add(decisionContext.BillingCooldown)
		return result
	case FailureCategoryRateLimited:
		return rateLimitDecision(attempt, decisionContext)
	case FailureCategoryModelUnavailable:
		retry := retryUnlessExplicitlyUnknown(attempt.Evidence)
		if decisionContext.Operation.ReplayPolicy() == execution.ReplayPolicyRequireRejectedBeforeProcessing {
			ruleID := RuleID("images.model_unavailable")
			if decisionContext.Operation == execution.OperationEmbeddingsCreate {
				ruleID = "embeddings.model_unavailable"
			}
			if decisionContext.Operation == execution.OperationRerank {
				ruleID = "rerank.model_unavailable"
			}
			return decision(
				category,
				origin,
				scopeOrDefault(scope, execution.ErrorScopeModel),
				retry,
				EffectNone,
				ruleID,
			)
		}
		result := decision(
			category,
			origin,
			scopeOrDefault(scope, execution.ErrorScopeModel),
			retry,
			EffectCooldownCredential,
			"model.unavailable",
		)
		result.CooldownUntil = attempt.Now.Add(time.Hour)
		return result
	case FailureCategoryInvalidKey:
		return decision(
			category,
			origin,
			scopeOrDefault(scope, execution.ErrorScopeCredential),
			retryUnlessExplicitlyUnknown(attempt.Evidence),
			EffectRecordCredentialFailure,
			"auth.invalid_credential",
		)
	case FailureCategoryAuthenticationRequired:
		return authenticationDecision(attempt, decisionContext)
	case FailureCategoryUpstreamHostError:
		if origin != execution.ErrorOriginUpstream {
			return decision(
				category,
				origin,
				scopeOrDefault(scope, execution.ErrorScopeRequest),
				RetryNone,
				EffectNone,
				"upstream.host_error.local_failure",
			)
		}
		if decisionContext.WebSocket &&
			attempt.Evidence.ReplaySafety != execution.ReplaySafetyRejectedBeforeProcessing {
			return decision(
				category,
				origin,
				scopeOrDefault(scope, execution.ErrorScopeGroup),
				RetryNone,
				EffectSkipGroup,
				"upstream.host_error.replay_unsafe",
			)
		}
		if attempt.BufferedStream && attempt.HTTPCommitted && !attempt.PayloadReleased &&
			attempt.ClientVisibleBytes > 0 && !decisionContext.BufferedReplayEligible {
			return decision(
				category,
				origin,
				scopeOrDefault(scope, execution.ErrorScopeGroup),
				RetryNone,
				EffectNone,
				"safety.buffered_replay_ineligible",
			)
		}
		ruleID := RuleID("upstream.host_error.retry")
		if attempt.Evidence.ReplaySafety == execution.ReplaySafetyRejectedBeforeProcessing {
			ruleID = "upstream.host_error.rejected_before_processing"
		} else if attempt.Evidence.ReplaySafety != execution.ReplaySafetyUnknown &&
			requestMayReplayAfterResponse(decisionContext) {
			ruleID = "upstream.host_error.read_only"
		}
		result := decision(
			category,
			origin,
			scopeOrDefault(scope, execution.ErrorScopeGroup),
			RetryNextCandidate,
			EffectSkipGroup,
			ruleID,
		)
		if attempt.BufferedStream && attempt.HTTPCommitted && !attempt.PayloadReleased &&
			attempt.ClientVisibleBytes > 0 && decisionContext.BufferedReplayEligible {
			result.RuleID = "buffered_stream.retry_before_release_upstream_status"
		}
		return result
	case FailureCategoryConversionUnsupported:
		return decision(
			category,
			execution.ErrorOriginInternal,
			scopeOrDefault(scope, execution.ErrorScopeGroup),
			RetryNone,
			EffectSkipGroup,
			"conversion.unsupported",
		)
	case FailureCategoryClientError:
		if attempt.Evidence.ReplaySafety == execution.ReplaySafetyRejectedBeforeProcessing {
			return decision(
				category,
				origin,
				execution.ErrorScopeRequest,
				RetryNextCandidate,
				EffectNone,
				"upstream.http_4xx_rejected_before_processing",
			)
		}
		return decision(
			category,
			origin,
			scopeOrDefault(scope, execution.ErrorScopeRequest),
			RetryNone,
			EffectNone,
			"fallback.http_client_error",
		)
	case FailureCategoryOK:
		return decision(category, origin, scope, RetryNone, EffectNone, "success.upstream_response")
	default:
		return decision(category, origin, scope, RetryNone, EffectNone, ambiguousRuleID(attempt.Evidence))
	}
}

func retryUpstreamClientStatus(result Decision, attempt ExecutionAttempt) Decision {
	statusCode := attempt.statusCode()
	if statusCode < http.StatusBadRequest || statusCode >= http.StatusInternalServerError ||
		attempt.DownstreamCommitted || attempt.PayloadReleased || result.Retry != RetryNone {
		return result
	}
	result.Retry = RetryNextCandidate
	if result.Effect == EffectNone {
		result.RuleID = "upstream.http_4xx_retry"
	}
	return result
}

func transientCapacityDecision(attempt ExecutionAttempt) (Decision, bool) {
	evidence := attempt.Evidence
	if attempt.statusCode() == http.StatusTooManyRequests {
		return Decision{}, false
	}
	if evidence == nil || evidence.ReplaySafety != execution.ReplaySafetyRejectedBeforeProcessing ||
		originForEvidence(evidence) != execution.ErrorOriginUpstream ||
		(evidence.Kind != execution.ErrorKindHTTP && evidence.Kind != execution.ErrorKindProvider) {
		return Decision{}, false
	}
	codeValue := strings.ToLower(strings.TrimSpace(evidence.Code))
	overloaded := codeValue == "server_is_overloaded"
	rateLimited := codeValue == "rate_limit_exceeded"
	if overloaded == rateLimited {
		return Decision{}, false
	}
	category := FailureCategoryUpstreamHostError
	if rateLimited {
		category = FailureCategoryRateLimited
	}
	return decision(
		category,
		execution.ErrorOriginUpstream,
		evidence.ScopeHint,
		RetryNextCandidate,
		EffectNone,
		"candidate.transient_capacity",
	), true
}

func bufferedStreamRetryDecision(
	result Decision,
	attempt ExecutionAttempt,
	decisionContext DecisionContext,
) Decision {
	if !attempt.BufferedStream || !attempt.HTTPCommitted || attempt.PayloadReleased ||
		attempt.ClientVisibleBytes <= 0 || !decisionContext.BufferedReplayEligible ||
		attempt.Evidence == nil || result.Retry != RetryNone ||
		originForEvidence(attempt.Evidence) != execution.ErrorOriginUpstream {
		return result
	}
	// Only failures produced by the buffered collector may use this gate. In
	// particular, a legal provider incomplete result is not a transient retry.
	switch attempt.Evidence.Code {
	case "upstream_stream_terminated", "upstream_stream_idle_timeout", "upstream_protocol_error":
		return decision(
			FailureCategoryAmbiguous,
			execution.ErrorOriginUpstream,
			execution.ErrorScopeGroup,
			RetryNextCandidate,
			EffectSkipGroup,
			"buffered_stream.retry_before_release",
		)
	case "upstream_response_incomplete":
		return decision(
			FailureCategoryAmbiguous,
			execution.ErrorOriginUpstream,
			execution.ErrorScopeGroup,
			RetryNextCandidate,
			EffectSkipGroup,
			"buffered_stream.retry_before_release",
		)
	}
	if retryableUpstreamStatus(attempt.statusCode()) {
		// The upstream answered with a status the gateway treats as transient and
		// released no payload: this attempt may still switch candidate. Category,
		// scope and effect stay with the evidence, so a classified host error keeps
		// skipping its group instead of degrading to an unclassified fallback.
		result.Retry = RetryNextCandidate
		result.RuleID = "buffered_stream.retry_before_release_upstream_status"
		return result
	}
	// 上游以 2xx 状态开始流但未释放任何 payload 就失败（SSE 错误事件、连接中断等）：
	// 心跳已提交、payload 未释放，换候选是安全的。这类证据没有可重试的状态码，
	// 只能靠证据码识别（run finding: upstream 200 后无内容被误判为终局）。
	// 实际上游 4xx 已在判定阶段按安全门限授予候选切换；此处仅处理
	// 2xx 流式响应在未释放 payload 前中断的证据。
	if isSuccessStatus(attempt.statusCode()) {
		switch attempt.Evidence.Code {
		case "upstream_error", "upstream_sse_error":
			return decision(
				FailureCategoryAmbiguous,
				execution.ErrorOriginUpstream,
				execution.ErrorScopeGroup,
				RetryNextCandidate,
				EffectSkipGroup,
				"buffered_stream.retry_before_release",
			)
		}
	}
	return result
}
