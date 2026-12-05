package gateway

import (
	"context"
	"errors"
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
	result                     UpstreamResult
	decision                   health.Decision
	started, completed, now    time.Time
	canceled, performanceFault bool
}

// completeAttempt records an outcome and reports whether another candidate should be tried.
func (loop *attemptLoop) completeAttempt(attempt completedAttempt) bool {
	if handled, retry := loop.completeCommittedAttempt(attempt); handled {
		return retry
	}
	return loop.completeUncommittedAttempt(attempt)
}

func (loop *attemptLoop) completeCommittedAttempt(attempt completedAttempt) (bool, bool) {
	handler, ginContext, recorder, dispatch := loop.handler, loop.ginContext, loop.recorder, loop.dispatch
	selection, ref, normalizedCredential := attempt.selection, attempt.ref, attempt.credential
	result, decision := attempt.result, attempt.decision
	attemptStarted, attemptCompleted, attemptNow := attempt.started, attempt.completed, attempt.now
	requestCanceled, performanceFault := attempt.canceled, attempt.performanceFault
	if loop.stream && result.BufferedStream && result.HTTPCommitted && !result.PayloadReleased {
		// A heartbeat has committed HTTP, but no provider payload is visible;
		// this is the only committed state in which an explicit buffered retry
		// may proceed. Committed is intentionally left true.
		recordedAttempt := recorder.recordStreamAttempt(
			selection, normalizedCredential.secrets, result, decision, attemptStarted, attemptCompleted,
		)
		loop.lastAttemptIndex = recordedAttempt
		handler.applyGroupDecisionEffectForEntry(
			selection.Group, selection.CredentialID,
			refreshCooldownCredentialVersion(result, ref.Version),
			selection.EntryID, decision, result.StatusCode, attemptNow,
		)
		if decision.Effect == health.EffectSkipGroup {
			loop.iterator.SkipGroup(selection.GroupID)
		}
		if requestCanceled {
			recorder.completeCanceled(ginContext.Request.Context(), 0, recordedAttempt)
			return true, false
		}
		if decision.Retry != health.RetryNone && loop.forwardAttempts < loop.limit {
			recorder.retryIfAnotherForward(recordedAttempt)
			return true, true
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
		return true, false
	}
	if result.Committed {
		if recorder != nil {
			recordedAttempt := recorder.recordStreamAttempt(
				selection, normalizedCredential.secrets, result, decision, attemptStarted, attemptCompleted,
			)
			recorder.completeStream(result, optionalModelValue(selection.UpstreamModelID), recordedAttempt)
		}
		handler.applyGroupDecisionEffectForEntry(
			selection.Group,
			selection.CredentialID,
			0,
			selection.EntryID,
			decision,
			result.StatusCode,
			attemptNow,
		)
		if loop.stream && result.Stream.EndReason == StreamEndCleanEOF {
			if !performanceFault {
				handler.recordCredentialSuccess(selection.CredentialID, attemptNow)
			}
			handler.recordEntrySuccess(selection.GroupID, selection.EntryID, selection.CredentialID)
			if dispatch.metadata.PreviousResponseID == "" && affinityResultSuccessful(result, decision) {
				handler.recordAffinitySuccess(ginContext.Request.Context(), dispatch.affinity, selection, ref)
			}
		}
		return true, false
	}
	if requestCanceled {
		if recorder != nil {
			recordedAttempt := recorder.recordAttempt(
				selection,
				normalizedCredential.secrets,
				result,
				decision,
				attemptStarted,
				attemptCompleted,
			)
			recorder.completeCanceled(ginContext.Request.Context(), 0, recordedAttempt)
		}
		return true, false
	}
	return false, false
}

func (loop *attemptLoop) completeUncommittedAttempt(attempt completedAttempt) bool {
	handler, ginContext, recorder := loop.handler, loop.ginContext, loop.recorder
	selection, ref, normalizedCredential := attempt.selection, attempt.ref, attempt.credential
	result, decision := attempt.result, attempt.decision
	attemptStarted, attemptCompleted, attemptNow := attempt.started, attempt.completed, attempt.now
	performanceFault := attempt.performanceFault

	if !loop.stream && isSuccessfulUpstreamResponse(result) {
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
