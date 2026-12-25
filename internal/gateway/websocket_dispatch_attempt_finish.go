package gateway

import (
	"gpt-load/internal/codexrecovery"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
)

func (st *websocketTurnAttemptState) finishRetry(outcome *websocketAttemptOutcome) bool {
	if outcome.recoverySignal != "" && !st.recoveryUsed && !st.startedBound && st.requiredRef == nil &&
		outcome.retryableTurn && !outcome.result.Committed &&
		outcome.decision.Effect == health.EffectNone && outcome.forwardAttempts < st.limit && st.conn.ctx.Err() == nil {
		if _, _, changed := codexrecovery.Sanitize(outcome.candidate.payload); changed {
			st.recoveryUsed = true
			st.recoveryNext, st.recoveryRef = &outcome.candidate.selection, outcome.candidate.ref
			// A serial provider may close after rejection. Never close a
			// multiplex session: unrelated lanes can already be executing.
			if st.binding != nil && !st.binding.capabilities.Multiplex {
				_ = st.binding.session.Close()
				st.conn.mu.Lock()
				st.conn.binding = nil
				st.conn.mu.Unlock()
				st.binding = nil
			}
			st.recorder.retryIfAnotherForward(outcome.index)
			return true
		}
	}
	if outcome.retryableTurn && !outcome.result.Committed && outcome.newBinding &&
		(st.binding == nil || !st.binding.capabilities.Multiplex) && outcome.decision.Retry != health.RetryNone &&
		outcome.forwardAttempts < st.limit && st.requiredRef == nil && st.conn.ctx.Err() == nil {
		if st.binding != nil {
			_ = st.binding.session.Close()
			st.conn.mu.Lock()
			st.conn.binding = nil
			st.conn.mu.Unlock()
			st.binding = nil
		}
		st.recorder.retryIfAnotherForward(outcome.index)
		return true
	}
	return false
}
func (st *websocketTurnAttemptState) finishReconnect(outcome *websocketAttemptOutcome) bool {
	if !outcome.retryableTurn || outcome.result.Committed || !st.startedBound || (outcome.decision.Retry == health.RetryNone && outcome.recoverySignal == "") ||
		st.conn.ctx.Err() != nil || !st.conn.reserveReconnect() {
		return false
	}
	st.unlock()
	if outcome.result.Stream.EndReason == StreamEndNone {
		st.recorder.completeTransport(websocketFailureReason(outcome.result), outcome.attempt.input.UpstreamModelID, outcome.index)
	} else {
		st.recorder.completeStream(outcome.result, outcome.attempt.input.UpstreamModelID, outcome.index)
	}
	st.finish()
	st.conn.requestClientReconnect(st.requestID, string(outcome.decision.RuleID), string(outcome.decision.Retry))
	return true
}
func (st *websocketTurnAttemptState) finishCompletion(outcome *websocketAttemptOutcome) {
	if outcome.result.Committed {
		st.recorder.completeStream(outcome.result, outcome.attempt.input.UpstreamModelID, outcome.index)
	} else if st.conn.ctx.Err() != nil {
		st.recorder.completeCanceled(st.conn.ctx, outcome.result.StatusCode, outcome.index)
	} else if outcome.result.DispatchState == execution.DispatchNotSent && outcome.decision.Retry != health.RetryNone && st.rejectAttempt != nil {
		// 预算耗尽与候选耗尽保持相同优先级，未发送的可重试失败不覆盖上游拒绝。
		st.rejectAttempt()
	} else {
		st.fail()
	}
}
