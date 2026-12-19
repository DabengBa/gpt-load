package gateway

import (
	"gpt-load/internal/scheduler"
)

func (loop *attemptLoop) completeExhausted() {
	handler := loop.handler
	ginContext := loop.ginContext
	recorder := loop.recorder
	if rejected := loop.recoveryRejection; rejected != nil && rejected.result.HTTPCommitted && rejected.result.BufferedStream {
		recorder.completeStream(rejected.result, rejected.upstreamModel, rejected.attemptIndex)
		if err := handler.writeBufferedStreamError(ginContext, loop.dispatch.dialect.Protocol(), rejected.result.Stream.ResponseID); err != nil {
			handler.completeWriteTerminal(ginContext, recorder, rejected.result.StatusCode)
		}
		return
	}
	if loop.capacityBlocked {
		defer recordCapacityBlocked(recorder)
	}

	if loop.deferred.providerError != nil {
		recorder.completeProviderError(
			loop.deferred.providerError.result,
			loop.deferred.providerError.upstreamModel,
			loop.deferred.providerError.attemptIndex,
		)
		if err := handler.writeReason(ginContext, reasonUpstreamProtocol); err != nil {
			handler.completeWriteTerminal(ginContext, recorder, reasonUpstreamProtocol.Status)
		}
		return
	}
	if loop.deferred.response != nil {
		recorder.completeResponse(
			loop.deferred.response.result,
			loop.deferred.response.decision,
			loop.deferred.response.upstreamModel,
			loop.deferred.response.attemptIndex,
		)
		if err := handler.writeUpstreamResponse(ginContext, loop.deferred.response.result); err != nil {
			handler.completeWriteTerminal(
				ginContext,
				recorder,
				loop.deferred.response.result.StatusCode,
			)
			return
		}
		return
	}
	if loop.deferred.transport != nil {
		value := transportReason(loop.deferred.transport.result)
		recorder.completeTransport(value, loop.deferred.transport.upstreamModel, loop.deferred.transport.attemptIndex)
		if err := handler.writeReason(ginContext, value); err != nil {
			handler.completeWriteTerminal(ginContext, recorder, value.Status)
		}
		return
	}
	if conversion := loop.deferred.conversion; conversion != nil {
		value := transportReason(conversion.result)
		recorder.completeTransport(value, conversion.upstreamModel, conversion.attemptIndex)
		if err := handler.writeReason(ginContext, value); err != nil {
			handler.completeWriteTerminal(ginContext, recorder, value.Status)
		}
		return
	}
	if loop.iterator.StaticReason() == scheduler.ReasonModelRequiredByFilter {
		handler.completeReason(ginContext, recorder, reasonModelRequiredByFilter)
		return
	}
	if loop.parameterOverrideFailure != nil && loop.lastAttemptIndex < 0 {
		handler.completeReason(ginContext, recorder, *loop.parameterOverrideFailure)
		return
	}
	if loop.configurationChanged {
		handler.completeReason(ginContext, recorder, reasonConfigurationChanged)
		return
	}
	if loop.capacityBlocked {
		if recorder.dispatchReasonSummary == "" {
			recorder.setDispatchReasonSummary(loop.iterator.ExplainExhaustion(handler.now(), true))
		}
		handler.completeReason(ginContext, recorder, reasonScheduleCapacity)
		return
	}
	if recorder.dispatchReasonSummary == "" {
		recorder.setDispatchReasonSummary(loop.iterator.ExplainExhaustion(handler.now(), false))
	}
	handler.completeReason(ginContext, recorder, reasonNoCandidate)
}
