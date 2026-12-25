package gateway

import (
	"net/http"
	"time"

	"gpt-load/internal/codexrecovery"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
)

type websocketAttemptData struct {
	started         time.Time
	forwardAttempts int
	newBinding      bool
}
type websocketAttemptOutcome struct {
	candidate       websocketCandidate
	attempt         *websocketPreparedAttempt
	result          UpstreamResult
	decision        health.Decision
	recoverySignal  codexrecovery.Signal
	index           int
	retryableTurn   bool
	newBinding      bool
	forwardAttempts int
}

func (st *websocketTurnAttemptState) processAttemptResult(candidate websocketCandidate, attempt *websocketPreparedAttempt, result UpstreamResult, data websocketAttemptData) *websocketAttemptOutcome {
	decision := judgeUpstreamResult(result, st.h.now(), health.DecisionContext{DefaultRateLimitCooldown: fixedCooldown, Method: http.MethodPost, Operation: execution.OperationResponsesCreate, WebSocket: true})
	if st.original.previous == "" && result.Stream.EndReason == StreamEndCleanEOF &&
		decision.Category == health.FailureCategoryOK {
		st.recorder.observeFinalAffinityOutcome(st.affinity, candidate.selection, candidate.ref)
	}
	for _, name := range []string{"X-Request-Id", "Request-Id", "Openai-Request-Id", "X-Oai-Request-Id"} {
		if value := result.Header.Get(name); value != "" && len(value) <= 1024 {
			result.UpstreamRequestID = st.recorder.redactor.String(value, attempt.credential.secrets...)
			break
		}
	}
	recoverySignal := responsesRecoverySignal(result)
	if st.recoveryUsed && recoverySignal != "" {
		decision.Retry = health.RetryNone
	}
	result.Feedback = providerFeedbackForAttempt(result, decision, attempt.input.providerFeedback, true)
	performanceFault := isSuccessfulPerformanceFault(result, decision)
	if performanceFault {
		st.h.applyPerformanceFeedbackFailure(candidate.selection.Group, candidate.selection.CredentialID, candidate.selection.EntryID, result.StatusCode, st.h.now())
	}
	st.affinity.markBoundProviderFailure(candidate.selection, candidate.ref, result.DispatchState, decision)
	var index int
	if result.Stream.EndReason == StreamEndNone {
		index = st.recorder.recordAttempt(candidate.selection, attempt.credential.secrets, result, decision, data.started, st.recorder.now())
	} else {
		index = st.recorder.recordStreamAttempt(candidate.selection, attempt.credential.secrets, result, decision, data.started, st.recorder.now())
	}
	st.h.applyGroupDecisionEffectForEntry(candidate.selection.Group, candidate.ref.ID, 0, candidate.selection.EntryID, decision, result.StatusCode, st.h.now())
	if decision.Effect == health.EffectSkipGroup {
		st.iterator.SkipGroup(candidate.selection.GroupID)
	}
	st.fail = func() {
		if len(result.Body) > 0 {
			st.unlock()
			if err := st.conn.emit(st.conn.ctx, result.Body); err != nil {
				st.recorder.completeCanceled(st.conn.ctx, result.StatusCode, index)
				return
			}
			st.recorder.completeStream(result, attempt.input.UpstreamModelID, index)
			return
		}
		value := websocketFailureReason(result)
		st.recorder.completeTransport(value, attempt.input.UpstreamModelID, index)
		st.conn.emitReasonUntil(st.turn.lane, value, decision.CooldownUntil)
	}
	if len(result.Body) > 0 || (result.ExecutionError != nil && result.ExecutionError.Kind == execution.ErrorKindHTTP) {
		st.rejectAttempt = st.fail
	}
	if result.Stream.EndReason == StreamEndCleanEOF {
		if !performanceFault {
			st.h.recordCredentialSuccess(candidate.ref.ID, st.h.now())
		}
		st.h.recordEntrySuccess(candidate.selection.GroupID, candidate.selection.EntryID, candidate.ref.ID)
		if st.original.previous == "" && result.Committed && affinityResultSuccessful(result, decision) {
			st.h.recordAffinitySuccess(st.conn.ctx, st.affinity, candidate.selection, candidate.ref)
		}
	}
	retryableTurn := result.DispatchState == execution.DispatchNotSent ||
		(len(result.Body) > 0 && result.Stream.EndReason == StreamEndSSEError)
	return &websocketAttemptOutcome{candidate: candidate, attempt: attempt, result: result, decision: decision, recoverySignal: recoverySignal, index: index, retryableTurn: retryableTurn, newBinding: data.newBinding, forwardAttempts: data.forwardAttempts}
}
