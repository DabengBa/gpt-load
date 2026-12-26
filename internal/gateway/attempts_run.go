package gateway

import (
	"context"
	"time"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

func (loop *attemptLoop) run() {
	handler := loop.handler
	ginContext := loop.ginContext
	recorder := loop.recorder
	dispatch := loop.dispatch
	defer loop.releaseAttemptResources()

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
		reservation, action := loop.admitCandidate(selection, ref)
		if action == preparationExhausted {
			break
		}
		if action == preparationSkip {
			continue
		}
		if action == preparationStop {
			return
		}
		frozen := handler.freezeAttemptPricing(selection, prepared.observations, prepared.observationsAvailable)
		decision, current := handler.reserveAttemptBudget(loop.quotaAdmission, frozen, prepared.request.Body, recorder)
		if !current || !decision.Allowed {
			reservation.Release()
			loop.rejectBudget(decision, current)
			return
		}
		if cancel := loop.startAttempt(selection); cancel != nil {
			defer cancel()
		}
		input := loop.makeForwardInput(selection, ref, normalizedCredential, effectiveProxy, proxyFingerprint, prepared)
		if recorder != nil {
			recorder.freezeNextAttemptPricing(frozen)
		}
		completed := loop.forwardPreparedAttempt(selection, ref, candidate, input)
		completed.reservation = reservation
		loop.recordDispatch(completed.result.DispatchState)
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

func (loop *attemptLoop) rejectBudget(decision accessquota.Decision, current bool) {
	handler, ginContext, recorder := loop.handler, loop.ginContext, loop.recorder
	switch {
	case !current:
		loop.configurationChanged = true
		handler.completeConfigurationChanged(ginContext, recorder)
	case decision.ConcurrencyLimited:
		handler.completeReason(ginContext, recorder, reasonAccessKeyRateLimited)
	default:
		handler.completeAccessQuotaReason(ginContext, recorder, decision)
	}
}

func (loop *attemptLoop) markAttempt(selection scheduler.Selection) {
	loop.iterator.MarkAttempt(selection)

	loop.attemptSequence++
	loop.forwardAttempts++
	sharedGatewayMetrics().upstreamAttempt(loop.forwardAttempts > 1)
	loop.recoveryRejection = nil
	if previous := loop.deferred.response; previous != nil && previous.result.BufferedStream && previous.result.HTTPCommitted {
		loop.deferred.response = nil
	}
	if loop.firstProvider == nil {
		firstProvider := selection
		loop.firstProvider = &firstProvider
	}
	if loop.attemptSequence == 1 {
		if loop.dispatch.metadata.PreviousResponseID != "" {
			loop.recorder.setContinuityHit(true)
		} else {
			loop.recorder.observeAffinityHitComparison(selection)
		}
	}
	updateDebugHeaders(loop.ginContext.Writer.Header(), selection.Group.Name, loop.attemptSequence)
}

func (loop *attemptLoop) admitCandidate(selection scheduler.Selection, ref state.CredentialRef) (*state.CapacityReservation, preparationAction) {
	handler, recorder, dispatch := loop.handler, loop.recorder, loop.dispatch
	reservation, admission := handler.acquireCapacity(dispatch.snapshot, selection, ref, dispatch.affinity)
	if admission != state.CapacityAdmitted {
		if admission != state.CapacityFull && admission != state.CapacityRecoveryFull {
			loop.configurationChanged = true
			loop.iterator.SkipEntry(capacityKey(selection))
			loop.firstProviderDisallowed = true
			return nil, preparationSkip
		}
		loop.capacityBlocked = true
		if dispatch.affinity.boundTarget.Valid() && affinityTargetForSelection(selection, ref) == dispatch.affinity.boundTarget {
			recorder.capacityBlocked = true
		}
		loop.iterator.SkipEntryForCapacity(capacityKey(selection))
		loop.firstProviderDisallowed = true
		return nil, preparationSkip
	}
	if !loop.failoverDeadline.IsZero() && !handler.now().Before(loop.failoverDeadline) {
		recorder.setRetryStopReason("failover_timeout")
		recorder.setDispatchReasonSummary(loop.iterator.ExplainExhaustion(handler.now(), false))
		reservation.Release()
		return nil, preparationExhausted
	}
	if loop.forwardAttempts > 0 && handler.retryBudget != nil {
		token, ok := handler.retryBudget.ReserveExtra(dispatch.model, loop.retryBudgetPercent)
		if !ok {
			loop.retryBudgetExhausted = true
			recorder.setRetryStopReason("retry_budget_exhausted")
			recorder.setDispatchReasonSummary(loop.iterator.ExplainExhaustion(handler.now(), false))
			reservation.Release()
			return nil, preparationExhausted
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
		return nil, preparationStop
	}
	return reservation, preparationReady
}
func (loop *attemptLoop) recordDispatch(status execution.DispatchState) {
	handler, ginContext, dispatch := loop.handler, loop.ginContext, loop.dispatch
	if status == execution.DispatchNotSent {
		loop.forwardAttempts--
		if loop.forwardAttempts == 0 {
			if loop.deadlineCancel != nil {
				loop.deadlineCancel()
				loop.deadlineCancel = nil
			}
			if !loop.bufferedTimeoutFrozen {
				loop.requestContext = ginContext.Request.Context()
			}
			loop.firstForwardAt = time.Time{}
			loop.failoverDeadline = time.Time{}
		}
	}
	if loop.forwardAttempts == 1 && status == execution.DispatchMaybeSent && handler.retryBudget != nil {
		handler.retryBudget.ObserveFirstForward(dispatch.model, loop.retryBudgetPercent)
	}
	if loop.retryToken != nil {
		if status == execution.DispatchNotSent {
			loop.retryToken.Release()
		}
		loop.retryToken = nil
	}
}

func (loop *attemptLoop) releaseAttemptResources() {
	recorder := loop.recorder
	if loop.deadlineCancel != nil {
		loop.deadlineCancel()
	}
	if loop.retryToken != nil {
		loop.retryToken.Release()
	}
	if loop.retryBudgetExhausted && recorder.retryStopReason == "" {
		recorder.setRetryStopReason("retry_budget_exhausted")
	}
}

func (loop *attemptLoop) startAttempt(selection scheduler.Selection) context.CancelFunc {
	handler, dispatch := loop.handler, loop.dispatch
	if loop.firstForwardAt.IsZero() {
		loop.firstForwardAt = handler.now()
		if timeout := selection.Group.Timeouts.Request; !loop.buffered && timeout > 0 {
			loop.requestContext, loop.deadlineCancel = context.WithTimeout(loop.requestContext, timeout)
		}
		if seconds := dispatch.snapshot.Settings.FailoverTimeoutSeconds; seconds > 0 {
			loop.failoverDeadline = loop.firstForwardAt.Add(time.Duration(seconds) * time.Second)
		}
	}

	loop.markAttempt(selection)
	if loop.buffered && !loop.bufferedTimeoutFrozen {
		loop.bufferedTimeoutFrozen = true
		if timeout := selection.Group.Timeouts.StreamTotal; timeout > 0 {
			ctx, cancel := context.WithTimeout(loop.requestContext, timeout)
			loop.requestContext = ctx
			return cancel
		}
	}
	return nil
}
