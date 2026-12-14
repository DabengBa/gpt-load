package gateway

import (
	"context"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

func (loop *attemptLoop) run() {
	handler := loop.handler
	ginContext := loop.ginContext
	recorder := loop.recorder
	dispatch := loop.dispatch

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
		reservation, admission := handler.acquireCapacity(dispatch.snapshot, selection, ref, dispatch.affinity)
		if admission != state.CapacityAdmitted {
			if admission != state.CapacityFull {
				loop.configurationChanged = true
				loop.iterator.SkipEntry(capacityKey(selection))
				loop.firstProviderDisallowed = true
				continue
			}
			loop.capacityBlocked = true
			loop.iterator.SkipEntry(capacityKey(selection))
			loop.firstProviderDisallowed = true
			continue
		}
		frozen := handler.freezeAttemptPricing(selection, prepared.observations, prepared.observationsAvailable)
		decision, current := handler.reserveAttemptBudget(loop.quotaAdmission, frozen, prepared.request.Body, recorder)
		if !current || !decision.Allowed {
			reservation.Release()
			loop.rejectBudget(decision, current)
			return
		}
		loop.markAttempt(selection)
		if loop.buffered && !loop.bufferedTimeoutFrozen {
			loop.bufferedTimeoutFrozen = true
			if timeout := selection.Group.Timeouts.StreamTotal; timeout > 0 {
				var cancel context.CancelFunc
				loop.requestContext, cancel = context.WithTimeout(loop.requestContext, timeout)
				defer cancel()
			}
		}
		input := loop.makeForwardInput(selection, ref, normalizedCredential, effectiveProxy, proxyFingerprint, prepared)
		if recorder != nil {
			recorder.freezeNextAttemptPricing(frozen)
		}
		completed := loop.forwardPreparedAttempt(selection, ref, candidate, reservation, input)
		if loop.prepareResponsesRecovery(prepared, &completed) {
			continue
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
