package gateway

import (
	"gpt-load/internal/codexrecovery"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/protocol"
)

func (loop *attemptLoop) prepareResponsesRecovery(prepared preparedRequest, attempt *completedAttempt) bool {
	dispatch, recorder := loop.dispatch, loop.recorder
	selection, ref, normalizedCredential := attempt.selection, attempt.ref, attempt.credential
	result, decision := attempt.result, attempt.decision
	attemptStarted, attemptCompleted, requestCanceled := attempt.started, attempt.completed, attempt.canceled
	// Recovery must precede the heartbeat-committed terminal branch. Keep
	// the original result, writer and buffered session; ForwardStream owns a
	// fresh attempt spool on the next iteration.
	if !requestCanceled && loop.operation == execution.OperationResponsesCreate &&
		dispatch.dialect.Protocol() == protocol.OpenAIResponses &&
		execution.RouteMode(selection.RouteMode) == execution.RouteNative &&
		(!result.Committed || (loop.buffered && loop.bufferedReplayEligible && result.BufferedStream && result.HTTPCommitted && !result.PayloadReleased)) &&
		responsesRecoverySignal(result) != "" {
		if loop.recoveryUsed {
			attempt.decision.Retry = health.RetryNone
		} else if decision.Effect == health.EffectNone && loop.forwardAttempts < loop.limit {
			if _, _, changed := codexrecovery.Sanitize(prepared.request.Body); changed {
				recordAttempt := recorder.recordAttempt
				if result.Committed {
					recordAttempt = recorder.recordStreamAttempt
				}
				recordedAttempt := recordAttempt(selection, normalizedCredential.secrets, result, decision, attemptStarted, attemptCompleted)
				loop.lastAttemptIndex = recordedAttempt
				loop.deferred.response = &deferredAttempt{result: result, decision: decision, upstreamModel: optionalModelValue(selection.UpstreamModelID), attemptIndex: recordedAttempt}
				loop.recoveryRejection = loop.deferred.response
				if result.ProviderErrorBeforeCommit {
					loop.deferred.providerError = loop.deferred.response
				}
				loop.recoveryUsed, loop.prepared.recoverHistory = true, true
				loop.prepared.cached = nil
				loop.recoveryNext, loop.recoveryRef = &selection, ref
				recorder.retryIfAnotherForward(recordedAttempt)
				return true
			}
		}
	}
	return false
}
