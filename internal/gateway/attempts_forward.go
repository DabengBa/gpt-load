package gateway

import (
	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/protocol"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"net/http"
	"time"
)

func (loop *attemptLoop) forwardPreparedAttempt(selection scheduler.Selection, ref state.CredentialRef, candidate preparedCandidate, input ForwardInput) completedAttempt {
	handler, ginContext, recorder, dispatch := loop.handler, loop.ginContext, loop.recorder, loop.dispatch
	normalizedCredential := candidate.credential
	attemptStarted := recorder.beforeForward()
	providerFeedback := newProviderFeedbackMeasurement(recorder.now, attemptStarted)
	input.providerFeedback = providerFeedback
	var result UpstreamResult
	capture := captureFromContext(ginContext)
	captureAttempt, captureObserver, attemptContext, captureStarted := capture.beginForward(
		loop.requestContext,
		input,
	)
	dispatch.affinity.markBoundAttempt(selection, ref)
	if loop.stream {
		result = handler.forwarder.ForwardStream(attemptContext, input, ginContext.Writer)
	} else {
		result = handler.forwarder.Forward(attemptContext, input)
	}
	result = capture.normalizeAndFinishForwardOwned(captureAttempt, captureObserver, result, captureStarted)
	providerFeedback.complete()
	loop.bindUnaryResponse(input, &result)
	attemptCompleted := time.Time{}
	if recorder != nil {
		attemptCompleted = recorder.now()
	}
	requestCanceled := ginContext.Request.Context().Err() != nil || loop.requestContext.Err() != nil
	if loop.stream && result.Committed && result.Stream.EndReason == StreamEndNone {
		if result.Err == nil && result.ExecutionError != nil {
			// 上游以错误结束但没走到任何流级终止观测（buffered 心跳已提交、payload 未释放）。
			// 记成正常结束会丢掉执行层证据：裁决退化成「无证据」、请求日志把失败记成成功。
			result.Stream = streamTerminalObservationWithResponseID(
				StreamEndUpstreamFailure,
				result.Stream.ResponseID,
			)
		} else {
			result.Stream = prioritizeStreamObservation(
				ginContext.Request.Context(),
				result.Err,
				result.Stream,
			)
		}
	}
	attemptNow := handler.now()
	resultForDecision := result
	if requestCanceled {
		if loop.requestContext.Err() != nil {
			resultForDecision.Err = loop.requestContext.Err()
		} else {
			resultForDecision.Err = ginContext.Request.Context().Err()
		}
	}
	decision := judgeUpstreamResult(
		resultForDecision,
		attemptNow,
		loop.decisionContextForSelection(selection),
	)
	if loop.operation == execution.OperationResponsesCreate && dispatch.dialect.Protocol() == protocol.OpenAIResponses {
		decision = responsesBufferedRecoveryDecision(resultForDecision, decision, loop.buffered && loop.bufferedReplayEligible)
	}
	// Interactions create is not replayable once dispatch may have reached the
	// provider, even when buffered Responses recovery would otherwise retry.
	if selection.ChannelID == channel.GeminiInteractions && resultForDecision.DispatchState == execution.DispatchMaybeSent &&
		(loop.operation == execution.OperationInteractionsCreate || loop.operation == execution.OperationResponsesCreate || loop.operation == execution.OperationChatCompletion) {
		decision.Retry = health.RetryNone
	}
	result.Feedback = providerFeedbackForAttempt(result, decision, providerFeedback, loop.stream)
	performanceFault := isSuccessfulPerformanceFault(result, decision)
	if performanceFault {
		handler.applyPerformanceFeedbackFailure(
			selection.Group,
			selection.CredentialID,
			selection.EntryID,
			result.StatusCode,
			attemptNow,
		)
	}
	dispatch.affinity.markBoundProviderFailure(selection, ref, resultForDecision.DispatchState, decision)

	return completedAttempt{
		selection: selection, ref: ref, credential: normalizedCredential,
		result: result, decision: decision,
		started: attemptStarted, completed: attemptCompleted, now: attemptNow,
		canceled: requestCanceled, performanceFault: performanceFault,
	}
}

func (loop *attemptLoop) bindUnaryResponse(input ForwardInput, result *UpstreamResult) {
	if !loop.stream && result.HasResponse() && !result.ProviderErrorBeforeCommit &&
		result.DispatchState != execution.DispatchLocal &&
		result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices {
		if input.OnResponse != nil {
			if err := input.OnResponse(result.Body); err != nil {
				result.Err = err
				result.ExecutionError = &execution.ErrorEvidence{
					Kind: execution.ErrorKindInternal, OriginHint: execution.ErrorOriginInternal,
					ScopeHint: execution.ErrorScopeRequest, Code: "response_binding_conflict",
					Summary: "Response ownership could not be recorded.", ReplaySafety: execution.ReplaySafetyUnknown,
				}
			}
		}
	}
}
