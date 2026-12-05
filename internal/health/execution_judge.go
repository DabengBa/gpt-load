package health

import (
	"context"
	"errors"
	"net/http"
	"time"

	"gpt-load/internal/execution"
)

// ExecutionAttempt is the provider-neutral evidence used for one health and
// retry decision after an executor call.
type ExecutionAttempt struct {
	DispatchState execution.DispatchState
	StatusCode    int
	Header        http.Header
	Evidence      *execution.ErrorEvidence
	// EmptyCompletion is a gateway-generated diagnosis, not an upstream code.
	EmptyCompletion     bool
	DownstreamCommitted bool
	// HTTPCommitted is true once the gateway has sent response headers or a
	// heartbeat. It is deliberately independent from payload release.
	HTTPCommitted bool
	// PayloadReleased is irreversible: a true value means real upstream
	// payload bytes were made visible to the client.
	PayloadReleased bool
	// ClientVisibleBytes includes heartbeats and released payload bytes.
	ClientVisibleBytes int64
	// BufferedStream identifies the explicit buffered-stream retry contract.
	BufferedStream bool
	DownstreamErr  error
	Now            time.Time
}

// contentFilterErrorCode marks upstream evidence for a response that a content
// filter blocked while releasing no assistant content.
const contentFilterErrorCode = "upstream_content_filter"

// contentFilterRuleID is the stable rule that records such a response as a
// client error with no retry and no runtime effect on credential or group.
const contentFilterRuleID = RuleID("content_filter.no_content")

const emptyCompletionErrorCode = "upstream_empty_completion"
const emptyCompletionRuleID = RuleID("upstream.empty_completion")

// JudgeExecution decides the complete GPT-Load retry and runtime effect for one
// executor result.
func JudgeExecution(attempt ExecutionAttempt, decisionContext DecisionContext) Decision {
	decisionContext = normalizeDecisionContext(decisionContext)
	if result, ok := downstreamDecision(attempt); ok {
		return result
	}
	if attempt.Evidence == nil {
		return missingEvidenceDecision(attempt, decisionContext)
	}
	if attempt.Evidence.Kind == execution.ErrorKindCanceled {
		return decision(
			FailureCategoryDownstreamCancel,
			execution.ErrorOriginDownstream,
			execution.ErrorScopeRequest,
			RetryNone,
			EffectNone,
			"safety.execution_canceled",
		)
	}
	if attempt.DispatchState == execution.DispatchNotSent {
		return notSentDecision(attempt, decisionContext)
	}
	if attempt.DispatchState != execution.DispatchMaybeSent {
		return decision(
			FailureCategoryAmbiguous,
			originForEvidence(attempt.Evidence),
			attempt.Evidence.ScopeHint,
			RetryNone,
			EffectNone,
			"fallback.invalid_dispatch_state",
		)
	}
	if !attempt.ResponseStarted() &&
		(attempt.Evidence.Kind == execution.ErrorKindTransport || attempt.Evidence.Kind == execution.ErrorKindTimeout) {
		return transportBeforeResponseDecision(attempt, decisionContext)
	}
	if attempt.StatusCode >= http.StatusContinue && attempt.StatusCode < http.StatusOK {
		return decision(
			FailureCategoryAmbiguous,
			execution.ErrorOriginUpstream,
			execution.ErrorScopeRequest,
			RetryNone,
			EffectNone,
			"safety.final_informational_response",
		)
	}
	if attempt.EmptyCompletion && attempt.Evidence.Code == emptyCompletionErrorCode {
		result := decision(
			FailureCategoryAmbiguous,
			originForEvidence(attempt.Evidence),
			scopeOrDefault(attempt.Evidence.ScopeHint, execution.ErrorScopeRequest),
			RetryNextCandidate,
			EffectNone,
			emptyCompletionRuleID,
		)
		result = constrainOperationReplay(result, attempt, decisionContext)
		return constrainCommittedDecision(result, attempt)
	}
	if attempt.Evidence.Code == contentFilterErrorCode {
		// The upstream answered successfully but the content filter removed the
		// assistant answer. The request is a client-side content failure, not a
		// credential or candidate failure: replaying it would be filtered again
		// and must not change credential or group health, yet the request is
		// recorded as failed instead of successful.
		return constrainCommittedDecision(decision(
			FailureCategoryClientError,
			originForEvidence(attempt.Evidence),
			scopeOrDefault(attempt.Evidence.ScopeHint, execution.ErrorScopeRequest),
			RetryNone,
			EffectNone,
			contentFilterRuleID,
		), attempt)
	}
	category := classifyExecutionEvidence(attempt)
	result := decisionForExecutionCategory(category, attempt, decisionContext)
	result = bufferedStreamRetryDecision(result, attempt, decisionContext)
	result = retryUpstreamClientStatus(result, attempt)
	if attempt.Evidence.ReplaySafety == execution.ReplaySafetyUnknown &&
		result.RuleID == "fallback.ambiguous" {
		result.RuleID = "safety.replay_unknown"
	}
	result = constrainOperationReplay(result, attempt, decisionContext)
	return constrainCommittedDecision(result, attempt)
}

func downstreamDecision(attempt ExecutionAttempt) (Decision, bool) {
	if errors.Is(attempt.DownstreamErr, context.Canceled) ||
		errors.Is(attempt.DownstreamErr, context.DeadlineExceeded) {
		return decision(
			FailureCategoryDownstreamCancel,
			execution.ErrorOriginDownstream,
			execution.ErrorScopeRequest,
			RetryNone,
			EffectNone,
			"safety.downstream_cancel",
		), true
	}
	if attempt.DownstreamErr != nil {
		return decision(
			FailureCategoryAmbiguous,
			execution.ErrorOriginDownstream,
			execution.ErrorScopeRequest,
			RetryNone,
			EffectNone,
			"safety.downstream_write_failed",
		), true
	}
	if attempt.DownstreamCommitted && attempt.Evidence == nil && isSuccessStatus(attempt.StatusCode) {
		return decision(
			FailureCategoryOK,
			execution.ErrorOriginUpstream,
			"",
			RetryNone,
			EffectNone,
			"success.committed_stream",
		), true
	}
	return Decision{}, false
}

func missingEvidenceDecision(attempt ExecutionAttempt, decisionContext DecisionContext) Decision {
	if attempt.DispatchState.Valid() && isSuccessStatus(attempt.StatusCode) {
		return decision(
			FailureCategoryOK,
			execution.ErrorOriginUpstream,
			"",
			RetryNone,
			EffectNone,
			"success.upstream_response",
		)
	}
	if retryableUpstreamStatus(attempt.statusCode()) {
		// The upstream answered with a status the gateway treats as
		// transient but exposed no classifiable evidence. The candidate is
		// suspected, not proven: count the failure against its credential so
		// a candidate that keeps answering this way reaches the blacklist
		// threshold and is released by local blacklist maintenance, and
		// switch candidate for this request instead of failing it.
		result := decision(
			FailureCategoryAmbiguous,
			originForDispatch(attempt.DispatchState),
			execution.ErrorScopeCredential,
			RetryNextCandidate,
			EffectRecordCredentialFailure,
			"fallback.missing_evidence_retry",
		)
		result = constrainOperationReplay(result, attempt, decisionContext)
		return constrainCommittedDecision(result, attempt)
	}
	return decision(
		FailureCategoryAmbiguous,
		originForDispatch(attempt.DispatchState),
		"",
		RetryNone,
		EffectNone,
		"fallback.missing_evidence",
	)
}

func notSentDecision(attempt ExecutionAttempt, decisionContext DecisionContext) Decision {
	if result, ok := candidatePreparationDecision(attempt.Evidence); ok {
		return result
	}
	if attempt.Evidence.Hint == execution.FailureHintRefreshRequired {
		return authenticationDecision(attempt, decisionContext)
	}
	if attempt.Evidence.Hint == execution.FailureHintRefreshUnavailable {
		return refreshTemporarilyUnavailableDecision(attempt, decisionContext)
	}
	if attempt.Evidence.Hint == execution.FailureHintReauthorizationRequired {
		return decision(
			FailureCategoryAuthenticationRequired,
			execution.ErrorOriginUpstream,
			execution.ErrorScopeCredential,
			RetryNextCandidate,
			EffectNone,
			"auth.reauthorization_required",
		)
	}
	switch attempt.Evidence.Kind {
	case execution.ErrorKindHTTP:
		if originForEvidence(attempt.Evidence) == execution.ErrorOriginUpstream &&
			attempt.Evidence.StatusCode >= http.StatusBadRequest && attempt.Evidence.StatusCode <= 599 {
			// 握手可返回 HTTP 拒绝，但业务请求尚未发送。保留发送证据，复用既有健康规则。
			evidence := attempt.Evidence.Clone()
			evidence.ReplaySafety = execution.ReplaySafetyRejectedBeforeProcessing
			attempt.Evidence = &evidence
			category := classifyExecutionEvidence(attempt)
			return constrainCommittedDecision(decisionForExecutionCategory(category, attempt, decisionContext), attempt)
		}
		return decision(FailureCategoryAmbiguous, originForEvidence(attempt.Evidence), attempt.Evidence.ScopeHint,
			RetryNone, EffectNone, "fallback.not_sent")
	case execution.ErrorKindTransport, execution.ErrorKindTimeout:
		return decision(
			FailureCategoryUpstreamHostError,
			execution.ErrorOriginUpstream,
			execution.ErrorScopeGroup,
			RetryNextCandidate,
			EffectSkipGroup,
			"transport.not_sent",
		)
	case execution.ErrorKindConversionUnsupported:
		return decision(
			FailureCategoryConversionUnsupported,
			execution.ErrorOriginInternal,
			execution.ErrorScopeGroup,
			RetryNextCandidate,
			EffectSkipGroup,
			"conversion.not_sent",
		)
	case execution.ErrorKindInvalidRequest:
		return decision(
			FailureCategoryClientError,
			originForEvidence(attempt.Evidence),
			scopeOrDefault(attempt.Evidence.ScopeHint, execution.ErrorScopeRequest),
			RetryNone,
			EffectNone,
			"request.invalid_before_dispatch",
		)
	default:
		return decision(
			FailureCategoryAmbiguous,
			originForEvidence(attempt.Evidence),
			attempt.Evidence.ScopeHint,
			RetryNone,
			EffectNone,
			"fallback.not_sent",
		)
	}
}

func transportBeforeResponseDecision(attempt ExecutionAttempt, decisionContext DecisionContext) Decision {
	if !attempt.ResponseStarted() &&
		(attempt.Evidence.Kind == execution.ErrorKindTransport || attempt.Evidence.Kind == execution.ErrorKindTimeout) {
		if attempt.BufferedStream && attempt.HTTPCommitted && !attempt.PayloadReleased &&
			attempt.ClientVisibleBytes > 0 && decisionContext.BufferedReplayEligible {
			return decision(
				FailureCategoryAmbiguous,
				execution.ErrorOriginUpstream,
				execution.ErrorScopeGroup,
				RetryNextCandidate,
				EffectSkipGroup,
				"buffered_stream.retry_before_release_unknown",
			)
		}
		return decision(
			FailureCategoryAmbiguous,
			execution.ErrorOriginUpstream,
			attempt.Evidence.ScopeHint,
			RetryNone,
			EffectNone,
			"transport.outcome_unknown",
		)
	}
	return Decision{}
}
