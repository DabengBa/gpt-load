package gateway

import (
	"errors"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

type preparationAction uint8

const (
	preparationReady preparationAction = iota
	preparationSkip
	preparationStop
	preparationExhausted
)

type preparedCandidate struct {
	prepared         preparedRequest
	credential       normalizedCredential
	proxy            outboundproxy.Effective
	proxyFingerprint string
}

func (loop *attemptLoop) prepareAttempt(selection scheduler.Selection, ref state.CredentialRef) (preparedCandidate, preparationAction) {
	encrypted, active := loop.handler.registry.ActiveEncryptedCredentialDataIfMatch(ref)
	if !active {
		loop.iterator.MarkAttempt(selection)
		// Stop replaying a stale reference after the first actual execution.
		if loop.firstProvider != nil {
			loop.firstProviderDisallowed = true
		}
		return preparedCandidate{}, preparationSkip
	}
	prepared := loop.prepared.get(selection)
	if prepared.err != nil {
		if errors.Is(prepared.err, dialect.ErrReasoningPolicyConflict) {
			loop.handler.completeReason(loop.ginContext, loop.recorder, reasonReasoningPolicyConflict)
			return preparedCandidate{}, preparationStop
		}
		loop.recordParameterOverrideFailure(selection, prepared.err)
		return preparedCandidate{}, preparationSkip
	}
	attemptObservations := prepared.observations
	attemptObservationsAvailable := prepared.observationsAvailable
	decryptedCredential, err := loop.handler.encryption.Decrypt(encrypted)
	if err != nil {
		loop.iterator.MarkAttempt(selection)
		if !loop.recordCandidatePreparationFailure(
			selection,
			attemptObservations,
			attemptObservationsAvailable,
			"credential_decrypt_failed",
			"Stored credential could not be decrypted.",
			execution.ErrorScopeCredential,
		) {
			return preparedCandidate{}, preparationExhausted
		}
		return preparedCandidate{}, preparationSkip
	}
	normalizedCredential, err := normalizeChannelCredential(
		loop.handler.channels,
		selection.ChannelID,
		decryptedCredential,
	)
	if err != nil {
		loop.iterator.MarkAttempt(selection)
		if !loop.recordCandidatePreparationFailure(
			selection,
			attemptObservations,
			attemptObservationsAvailable,
			"credential_normalization_failed",
			"Stored credential could not be prepared.",
			execution.ErrorScopeCredential,
		) {
			return preparedCandidate{}, preparationExhausted
		}
		return preparedCandidate{}, preparationSkip
	}
	effectiveProxy, proxyFingerprint, err := resolveAttemptProxy(
		loop.handler.encryption,
		selection.Group.Proxy,
	)
	if err != nil {
		loop.iterator.MarkAttempt(selection)
		if !loop.recordCandidatePreparationFailure(
			selection,
			attemptObservations,
			attemptObservationsAvailable,
			"group_proxy_prepare_failed",
			"Group proxy configuration could not be prepared.",
			execution.ErrorScopeGroup,
		) {
			return preparedCandidate{}, preparationExhausted
		}
		return preparedCandidate{}, preparationSkip
	}
	return preparedCandidate{prepared, normalizedCredential, effectiveProxy, proxyFingerprint}, preparationReady
}
