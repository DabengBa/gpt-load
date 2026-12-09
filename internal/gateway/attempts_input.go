package gateway

import (
	"gpt-load/internal/execution"
	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"strconv"
)

func (loop *attemptLoop) makeForwardInput(selection scheduler.Selection, ref state.CredentialRef, normalizedCredential normalizedCredential, effectiveProxy outboundproxy.Effective, proxyFingerprint string, prepared preparedRequest) ForwardInput {
	handler, recorder, dispatch := loop.handler, loop.recorder, loop.dispatch
	attemptObservations, attemptObservationsAvailable := prepared.observations, prepared.observationsAvailable
	executionRequestID := "untracked"
	if recorder != nil && recorder.requestID != "" {
		executionRequestID = recorder.requestID
	}
	input := ForwardInput{
		attemptTarget: attemptTarget{
			Group:             selection.Group,
			APIKey:            normalizedCredential.apiKey,
			CredentialSecrets: normalizedCredential.secrets,
			ChannelID:         string(selection.ChannelID),
			UpstreamModelID:   optionalModelValue(selection.UpstreamModelID),
			TargetConfig:      selection.ResolvedTarget.TargetConfig,
			Credential: execution.NewCredentialSnapshot(
				selection.CredentialID,
				ref.Version,
				ref.IdentityGeneration,
				normalizedCredential.payload,
			),
			Proxy:            effectiveProxy,
			ProxyFingerprint: proxyFingerprint,
		},
		attemptIdentity: attemptIdentity{
			RequestID:       executionRequestID,
			AttemptID:       executionRequestID + ":" + strconv.Itoa(loop.attemptSequence),
			AttemptSequence: uint32(loop.attemptSequence),
		},
		preparedRoute: preparedRoute{
			ConfiguredParameters:      append([]string(nil), prepared.configuredParameters...),
			ReasoningEffortOverridden: prepared.reasoningEffortOverridden,
			Request:                   prepared.request,
			ExternalModel:             dispatch.model,
			Operation:                 dispatch.metadata.Operation,
			RouteRequirement:          dispatch.metadata.RouteRequirement,
			ResponsesStorePreference:  dispatch.metadata.ResponsesStorePreference,
			ResponsesStoreDowngraded:  selection.ResponsesStoreDowngraded,
			RouteMode:                 execution.RouteMode(selection.RouteMode),
		},
		attemptEffects: attemptEffects{
			Dialect:        dispatch.dialect,
			ClientProtocol: dispatch.dialect.Protocol(),
			ObserveUsage:   attemptObservations.ObserveUsage,
			BufferedStream: loop.buffered,
			ContinuityKey:  dispatch.affinity.continuityKey,
			OnResponse:     handler.responseBindingObserver(recorder.accessKeyID, selection, ref, prepared.request, dispatch.originalModel, loop.stream),
			OnFirstResponse: func() {
				recorder.recordFirstResponse()
			},
		},
	}
	if recorder != nil {
		recorder.freezeNextAttemptPricing(
			handler.freezeAttemptPricing(
				selection,
				attemptObservations,
				attemptObservationsAvailable,
			),
		)
	}
	return input
}
