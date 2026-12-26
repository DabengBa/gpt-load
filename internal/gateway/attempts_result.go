package gateway

import (
	"context"
	"errors"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"net/http"
	"time"
)

type completedAttempt struct {
	selection                  scheduler.Selection
	ref                        state.CredentialRef
	credential                 normalizedCredential
	reservation                *state.CapacityReservation
	result                     UpstreamResult
	decision                   health.Decision
	started, completed, now    time.Time
	canceled, performanceFault bool
	recoverySettled            bool
}

// completeAttempt records an outcome and reports whether another candidate should be tried.
func (loop *attemptLoop) completeAttempt(attempt completedAttempt) bool {
	attempt.recoverySettled = loop.settleRecoveryReservation(attempt)
	defer attempt.reservation.Release()
	if handled, retry := loop.completeCommittedAttempt(attempt); handled {
		return retry
	}
	return loop.completeUncommittedAttempt(attempt)
}

func settleRecoveryReservation(handler *Handler, attempt completedAttempt) bool {
	if handler == nil || attempt.reservation == nil || attempt.reservation.RecoveryCycle() == 0 {
		return false
	}
	cycle := attempt.reservation.RecoveryCycle()
	outcome := state.RecoveryOutcomeNeutral
	apply := func(state.RecoverySettlement) bool { return true }
	if attempt.canceled || attempt.result.ExecutionError != nil && attempt.result.ExecutionError.Kind == execution.ErrorKindInternal {
		// Local failures and cancellation are not recovery evidence.
	} else if !attempt.performanceFault && attempt.result.StatusCode >= http.StatusOK && attempt.result.StatusCode < http.StatusMultipleChoices &&
		attempt.decision.Category == health.FailureCategoryOK && attempt.decision.Origin == execution.ErrorOriginUpstream &&
		attempt.result.DispatchState != execution.DispatchNotSent && attempt.result.DispatchState != execution.DispatchLocal {
		outcome = state.RecoveryOutcomeSuccess
		apply = func(settlement state.RecoverySettlement) bool {
			handler.recordCredentialSuccess(attempt.selection.CredentialID, attempt.now)
			handler.recordEntrySuccess(attempt.selection.GroupID, attempt.selection.EntryID, attempt.selection.CredentialID)
			return true
		}
	} else if attempt.decision.Effect != health.EffectNone {
		outcome = state.RecoveryOutcomeReisolate
		apply = func(settlement state.RecoverySettlement) bool {
			handler.applyGroupDecisionEffectForEntry(
				attempt.selection.Group, attempt.selection.CredentialID,
				refreshCooldownCredentialVersion(attempt.result, attempt.ref.Version),
				attempt.selection.EntryID, attempt.decision, attempt.result.StatusCode, attempt.now,
			)
			return true
		}
	}
	entry := state.EntryRuntimeView{Key: state.RouteEntryKey{GroupID: attempt.selection.GroupID, EntryID: attempt.selection.EntryID}}
	if registry, ok := handler.registry.(state.EntryRuntimeSource); ok {
		entry, _ = registry.EntryRuntime(entry.Key, attempt.now)
	}
	attempt.reservation.SettleRecovery(state.RecoverySettlement{
		Outcome:              outcome,
		Cycle:                cycle,
		CredentialID:         attempt.selection.CredentialID,
		CredentialGroupID:    attempt.selection.GroupID,
		CredentialGeneration: attempt.ref.IdentityGeneration,
		EntryKey:             state.RouteEntryKey{GroupID: attempt.selection.GroupID, EntryID: attempt.selection.EntryID},
		EntryFailureVersion:  entry.FailureVersion,
		Now:                  attempt.now,
		Apply:                apply,
	})
	// A stale reservation must not fall through to an unguarded health write.
	return true
}

func (loop *attemptLoop) settleRecoveryReservation(attempt completedAttempt) bool {
	if loop != nil {
		return settleRecoveryReservation(loop.handler, attempt)
	}
	return false
}

func (loop *attemptLoop) completeCommittedAttempt(attempt completedAttempt) (bool, bool) {
	result, decision := attempt.result, attempt.decision
	if attempt.recoverySettled {
		// Recovery settlement owns the health handoff for this attempt.
		decision.Effect = health.EffectNone
	}
	if loop.stream && result.BufferedStream && result.HTTPCommitted && !result.PayloadReleased {
		return true, loop.completeBufferedHeartbeatCommitted(attempt, decision)
	}
	if result.Committed {
		loop.completeCommittedStream(attempt, decision)
		return true, false
	}
	if attempt.canceled {
		loop.completeCanceledCommitted(attempt, decision)
		return true, false
	}
	return false, false
}

// completeBufferedHeartbeatCommitted handles a heartbeat that committed HTTP
// without a visible provider payload. It returns whether an explicit buffered
// retry may proceed.
func (loop *attemptLoop) completeBufferedHeartbeatCommitted(attempt completedAttempt, decision health.Decision) bool {
	handler, ginContext, recorder, dispatch := loop.handler, loop.ginContext, loop.recorder, loop.dispatch
	selection, ref, normalizedCredential := attempt.selection, attempt.ref, attempt.credential
	result := attempt.result
	recordedAttempt := recorder.recordStreamAttempt(
		selection, normalizedCredential.secrets, result, decision, attempt.started, attempt.completed,
	)
	loop.lastAttemptIndex = recordedAttempt
	handler.applyGroupDecisionEffectForEntry(
		selection.Group, selection.CredentialID,
		refreshCooldownCredentialVersion(result, ref.Version),
		selection.EntryID, decision, result.StatusCode, attempt.now,
	)
	if decision.Effect == health.EffectSkipGroup {
		loop.iterator.SkipGroup(selection.GroupID)
	}
	if attempt.canceled {
		recorder.completeCanceled(ginContext.Request.Context(), 0, recordedAttempt)
		return false
	}
	if decision.Retry != health.RetryNone && loop.forwardAttempts < loop.limit {
		// If selection exhausts after the heartbeat, finish with SSE, not a JSON error.
		if providerRefusal(result.ExecutionError, result.StatusCode) != "" {
			loop.deferred.response = &deferredAttempt{
				result: result, decision: decision,
				upstreamModel: optionalModelValue(selection.UpstreamModelID), attemptIndex: recordedAttempt,
			}
		}
		recorder.retryIfAnotherForward(recordedAttempt)
		return true
	}
	recorder.completeStream(result, optionalModelValue(selection.UpstreamModelID), recordedAttempt)
	if result.Stream.EndReason != StreamEndDownstreamWriteFailure &&
		result.Stream.EndReason != StreamEndClientCanceled &&
		result.Stream.EndReason != StreamEndServerShutdown &&
		!errors.Is(result.Err, context.Canceled) {
		if err := handler.writeBufferedStreamError(ginContext, dispatch.dialect.Protocol(), result.Stream.ResponseID); err != nil {
			handler.completeWriteTerminal(ginContext, recorder, result.StatusCode)
		}
	}
	return false
}

func (loop *attemptLoop) completeCommittedStream(attempt completedAttempt, decision health.Decision) {
	handler, ginContext, recorder, dispatch := loop.handler, loop.ginContext, loop.recorder, loop.dispatch
	selection, ref, normalizedCredential := attempt.selection, attempt.ref, attempt.credential
	result := attempt.result
	if recorder != nil {
		recordedAttempt := recorder.recordStreamAttempt(
			selection, normalizedCredential.secrets, result, decision, attempt.started, attempt.completed,
		)
		recorder.completeStream(result, optionalModelValue(selection.UpstreamModelID), recordedAttempt)
	}
	handler.applyGroupDecisionEffectForEntry(
		selection.Group, selection.CredentialID, 0, selection.EntryID, decision, result.StatusCode, attempt.now,
	)
	if loop.stream && result.Stream.EndReason == StreamEndCleanEOF {
		if !attempt.recoverySettled {
			if !attempt.performanceFault {
				handler.recordCredentialSuccess(selection.CredentialID, attempt.now)
			}
			handler.recordEntrySuccess(selection.GroupID, selection.EntryID, selection.CredentialID)
		}
		if dispatch.metadata.PreviousResponseID == "" && affinityResultSuccessful(result, decision) {
			handler.recordAffinitySuccess(ginContext.Request.Context(), dispatch.affinity, selection, ref)
		}
	}
}

func (loop *attemptLoop) completeCanceledCommitted(attempt completedAttempt, decision health.Decision) {
	recorder := loop.recorder
	if recorder == nil {
		return
	}
	selection, normalizedCredential := attempt.selection, attempt.credential
	recordedAttempt := recorder.recordAttempt(
		selection, normalizedCredential.secrets, attempt.result, decision, attempt.started, attempt.completed,
	)
	recorder.completeCanceled(loop.ginContext.Request.Context(), 0, recordedAttempt)
}

func (loop *attemptLoop) completeUncommittedAttempt(attempt completedAttempt) bool {
	handler, ginContext, recorder := loop.handler, loop.ginContext, loop.recorder
	selection, ref, normalizedCredential := attempt.selection, attempt.ref, attempt.credential
	result, decision := attempt.result, attempt.decision
	if attempt.recoverySettled {
		decision.Effect = health.EffectNone
	}
	attemptStarted, attemptCompleted, attemptNow := attempt.started, attempt.completed, attempt.now
	performanceFault := attempt.performanceFault

	if !loop.stream && isSuccessfulUpstreamResponse(result) && !attempt.recoverySettled {
		if !performanceFault {
			handler.recordCredentialSuccess(selection.CredentialID, attemptNow)
		}
		handler.recordEntrySuccess(selection.GroupID, selection.EntryID, selection.CredentialID)
	}
	recordedAttempt := recorder.recordAttempt(
		selection, normalizedCredential.secrets, result, decision, attemptStarted, attemptCompleted,
	)
	loop.lastAttemptIndex = recordedAttempt
	handler.applyGroupDecisionEffectForEntry(
		selection.Group,
		selection.CredentialID,
		refreshCooldownCredentialVersion(result, ref.Version),
		selection.EntryID,
		decision,
		result.StatusCode,
		attemptNow,
	)
	if decision.Effect == health.EffectSkipGroup {
		loop.iterator.SkipGroup(selection.GroupID)
	}
	if result.StatusCode >= http.StatusContinue && result.StatusCode < http.StatusOK {
		recorder.completeTransport(
			reasonUpstreamProtocol,
			optionalModelValue(selection.UpstreamModelID),
			recordedAttempt,
		)
		if err := handler.writeReason(ginContext, reasonUpstreamProtocol); err != nil {
			handler.completeWriteTerminal(ginContext, recorder, reasonUpstreamProtocol.Status)
		}
		return false
	}
	return loop.finishUncommittedAttempt(attempt, recordedAttempt)
}

func (loop *attemptLoop) finishUncommittedAttempt(attempt completedAttempt, recordedAttempt int) bool {
	handler, ginContext, recorder, dispatch := loop.handler, loop.ginContext, loop.recorder, loop.dispatch
	selection, ref := attempt.selection, attempt.ref
	result, decision := attempt.result, attempt.decision
	if result.ProviderErrorBeforeCommit {
		if decision.Retry != health.RetryNone {
			loop.deferred.providerError = &deferredAttempt{
				result:        result,
				decision:      decision,
				upstreamModel: optionalModelValue(selection.UpstreamModelID),
				attemptIndex:  recordedAttempt,
			}
			recorder.retryIfAnotherForward(recordedAttempt)
			return true
		}
		recorder.completeProviderError(
			result,
			optionalModelValue(selection.UpstreamModelID),
			recordedAttempt,
		)
		if err := handler.writeReason(ginContext, reasonUpstreamProtocol); err != nil {
			handler.completeWriteTerminal(ginContext, recorder, reasonUpstreamProtocol.Status)
		}
		return false
	}
	if result.HasResponse() {
		loop.deferred.response = &deferredAttempt{
			result: result, decision: decision, upstreamModel: optionalModelValue(selection.UpstreamModelID), attemptIndex: recordedAttempt,
		}
		if decision.Retry != health.RetryNone {
			recorder.retryIfAnotherForward(recordedAttempt)
			return true
		}
		recorder.completeResponse(result, decision, optionalModelValue(selection.UpstreamModelID), recordedAttempt)
		if err := handler.writeUpstreamResponse(ginContext, result); err != nil {
			handler.completeWriteTerminal(ginContext, recorder, result.StatusCode)
			return false
		}
		if dispatch.metadata.PreviousResponseID == "" && affinityResultSuccessful(result, decision) {
			handler.recordAffinitySuccess(ginContext.Request.Context(), dispatch.affinity, selection, ref)
		}
		return false
	}
	if errors.Is(result.Err, context.Canceled) {
		recorder.completeCanceled(ginContext.Request.Context(), 0, recordedAttempt)
		return false
	}
	if decision.Retry != health.RetryNone {
		deferred := &deferredAttempt{
			result: result, decision: decision, upstreamModel: optionalModelValue(selection.UpstreamModelID), attemptIndex: recordedAttempt,
		}
		if isConversionUnsupportedResult(result) {
			loop.deferred.conversion = deferred
		} else {
			loop.deferred.transport = deferred
		}
		recorder.retryIfAnotherForward(recordedAttempt)
		return true
	}
	value := transportReason(result)
	recorder.completeTransport(value, optionalModelValue(selection.UpstreamModelID), recordedAttempt)
	if err := handler.writeReason(ginContext, value); err != nil {
		handler.completeWriteTerminal(ginContext, recorder, value.Status)
	}
	return false
}
