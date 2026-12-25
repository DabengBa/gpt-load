package gateway

import (
	"time"
)

func (st *websocketTurnAttemptState) configureAttemptBudget(
	candidate websocketCandidate,
	attempt *websocketPreparedAttempt,
	forwardAttempts int,
	releaseInput func(),
) (int, bool) {
	if st.firstForwardAt.IsZero() {
		now := st.h.now()
		st.firstForwardAt = now
		if timeout := candidate.selection.Group.Timeouts.Request; timeout > 0 {
			deadline := time.Now().Add(timeout)
			if downstream, ok := st.conn.ctx.Deadline(); ok && downstream.Before(deadline) {
				deadline = downstream
			}
			st.totalDeadline = deadline
		}
		if seconds := st.snapshot.Settings.FailoverTimeoutSeconds; seconds > 0 {
			st.failoverDeadline = now.Add(time.Duration(seconds) * time.Second)
		}
	} else if !st.failoverDeadline.IsZero() && !st.h.now().Before(st.failoverDeadline) {
		st.recorder.setRetryStopReason("failover_timeout")
		st.recorder.setDispatchReasonSummary(st.iterator.ExplainExhaustion(st.h.now(), false))
		attempt.reservation.Release()
		releaseInput()
		if st.rejectAttempt != nil {
			st.rejectAttempt()
		} else if st.fail != nil {
			st.fail()
		}
		return 0, false
	}
	percent := st.snapshot.Settings.RetryBudgetPercent
	if forwardAttempts > 0 && st.h.retryBudget != nil {
		token, ok := st.h.retryBudget.ReserveExtra(st.model, percent)
		if !ok {
			st.retryBudgetExhausted = true
			st.recorder.setRetryStopReason("retry_budget_exhausted")
			st.recorder.setDispatchReasonSummary(st.iterator.ExplainExhaustion(st.h.now(), false))
			attempt.reservation.Release()
			releaseInput()
			if st.rejectAttempt != nil {
				st.rejectAttempt()
			} else if st.fail != nil {
				st.fail()
			}
			return 0, false
		}
		st.retryToken = token
	}
	return percent, true
}
