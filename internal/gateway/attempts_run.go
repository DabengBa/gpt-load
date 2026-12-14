package gateway

import (
	"context"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/state"
	"time"
)

func (loop *attemptLoop) run() {
	handler := loop.handler
	ginContext := loop.ginContext
	recorder := loop.recorder
	dispatch := loop.dispatch
	defer func() {
		if loop.deadlineCancel != nil {
			loop.deadlineCancel()
		}
		if loop.retryToken != nil {
			loop.retryToken.Release()
		}
		if loop.retryBudgetExhausted {
			recorder.setRetryStopReason("retry_budget_exhausted")
		}
	}()

	for loop.forwardAttempts < loop.limit {
		if ginContext.Request.Context().Err() != nil || loop.requestContext.Err() != nil {
			recorder.completeCanceled(loop.requestContext, 0, loop.lastAttemptIndex)
			return
		}
		selection, ref, step := loop.nextCandidate()
		if step == candidateExhausted {
			break
		}
		if step == candidateSkip {
			continue
		}
		candidate, action := loop.prepareAttempt(selection, ref)
		if action == preparationStop {
			return
		}
		if action == preparationExhausted {
			break
		}
		if action == preparationSkip {
			continue
		}
		prepared, normalizedCredential := candidate.prepared, candidate.credential
		effectiveProxy, proxyFingerprint := candidate.proxy, candidate.proxyFingerprint
		if !loop.admitQuota() {
			return
		}
		reservation, admission := handler.acquireCapacity(dispatch.snapshot, selection, ref, dispatch.affinity)
		if admission != state.CapacityAdmitted {
			if admission != state.CapacityFull && admission != state.CapacityRecoveryFull {
				loop.configurationChanged = true
				loop.iterator.SkipEntry(capacityKey(selection))
				loop.firstProviderDisallowed = true
				continue
			}
			loop.capacityBlocked = true
			if dispatch.affinity.boundTarget.Valid() && affinityTargetForSelection(selection, ref) == dispatch.affinity.boundTarget {
				recorder.capacityBlocked = true
			}
			loop.iterator.SkipEntry(capacityKey(selection))
			loop.firstProviderDisallowed = true
			continue
		}
		loop.iterator.MarkAttempt(selection)

		if !loop.failoverDeadline.IsZero() && !handler.now().Before(loop.failoverDeadline) {
			recorder.setRetryStopReason("failover_timeout")
			reservation.Release()
			break
		}
		if loop.forwardAttempts > 0 && handler.retryBudget != nil {
			token, ok := handler.retryBudget.ReserveExtra(dispatch.model, loop.retryBudgetPercent)
			if !ok {
				loop.retryBudgetExhausted = true
				reservation.Release()
				break
			}
			loop.retryToken = token
		}
		if loop.requestContext.Err() != nil {
			reservation.Release()
			if loop.retryToken != nil {
				loop.retryToken.Release()
				loop.retryToken = nil
			}
			recorder.completeCanceled(loop.requestContext, 0, loop.lastAttemptIndex)
			return
		}
		if loop.firstForwardAt.IsZero() {
			loop.firstForwardAt = handler.now()
			if timeout := selection.Group.Timeouts.Request; timeout > 0 {
				loop.requestContext, loop.deadlineCancel = context.WithTimeout(loop.requestContext, timeout)
			}
			if seconds := dispatch.snapshot.Settings.FailoverTimeoutSeconds; seconds > 0 {
				loop.failoverDeadline = loop.firstForwardAt.Add(time.Duration(seconds) * time.Second)
			}
		}

		loop.attemptSequence++
		loop.forwardAttempts++
		loop.recoveryRejection = nil
		if loop.firstProvider == nil {
			firstProvider := selection
			loop.firstProvider = &firstProvider
		}
		if loop.attemptSequence == 1 {
			if dispatch.metadata.PreviousResponseID != "" {
				recorder.setContinuityHit(true)
			} else {
				recorder.observeAffinityHitComparison(selection)
			}
		}
		updateDebugHeaders(ginContext.Writer.Header(), selection.Group.Name, loop.attemptSequence)
		input := loop.makeForwardInput(selection, ref, normalizedCredential, effectiveProxy, proxyFingerprint, prepared)
		completed := loop.forwardPreparedAttempt(selection, ref, candidate, input)
		completed.reservation = reservation
		if completed.result.DispatchState == execution.DispatchNotSent {
			loop.forwardAttempts--
			if loop.forwardAttempts == 0 {
				if loop.deadlineCancel != nil {
					loop.deadlineCancel()
					loop.deadlineCancel = nil
				}
				loop.requestContext = ginContext.Request.Context()
				loop.firstForwardAt = time.Time{}
				loop.failoverDeadline = time.Time{}
			}
		}
		if loop.forwardAttempts == 1 && completed.result.DispatchState == execution.DispatchMaybeSent && handler.retryBudget != nil {
			handler.retryBudget.ObserveFirstForward(dispatch.model, loop.retryBudgetPercent)
		}
		if loop.retryToken != nil {
			if completed.result.DispatchState == execution.DispatchNotSent {
				loop.retryToken.Release()
			}
			loop.retryToken = nil
		}
		if loop.prepareResponsesRecovery(prepared, &completed) {
			reservation.Release()
			continue
		}
		if completed.result.StatusCode >= 200 && completed.result.StatusCode < 300 &&
			completed.decision.Category == health.FailureCategoryOK {
			if dispatch.metadata.PreviousResponseID == "" {
				recorder.observeFinalAffinityOutcome(dispatch.affinity, selection, ref)
			}
		}
		if loop.completeAttempt(completed) {
			continue
		}
		return
	}

	loop.completeExhausted()
}
