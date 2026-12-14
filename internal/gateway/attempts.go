package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/gin-gonic/gin"
	"gpt-load/internal/accessquota"
	"gpt-load/internal/channel"
	"gpt-load/internal/codexrecovery"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/parameteroverride/prepare"
	"gpt-load/internal/protocol"
	"gpt-load/internal/ratelimit"

	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

// deferredAttempt records one retryable outcome that may still become the
// terminal answer when every candidate is exhausted.
type deferredAttempt struct {
	result        UpstreamResult
	decision      health.Decision
	upstreamModel string
	attemptIndex  int
}

// deferredAttempts groups the four fallback buckets with their terminal
// precedence: provider error > response > transport > conversion.
type deferredAttempts struct {
	response      *deferredAttempt
	transport     *deferredAttempt
	conversion    *deferredAttempt
	providerError *deferredAttempt
}

// preparedRequest is the per-candidate rewrite result: an applied override
// body plus refreshed attempt-local observations.
type preparedRequest struct {
	configuredParameters      []string
	reasoningEffortOverridden bool
	request                   *dialect.ParsedRequest
	observations              dialect.RequestMetadata
	observationsAvailable     bool
	err                       error
}

// preparedRequestCache is the per-request prepared-request cache. It keeps at
// most one candidate's rewrite so switching groups releases the old body
// instead of accumulating full request bodies across retries.
type preparedRequestCache struct {
	dialect       dialect.Dialect
	parsed        *dialect.ParsedRequest
	metadata      dialect.RequestMetadata
	externalModel string
	operation     execution.Operation

	groupID        uint
	entryID        string
	upstreamModel  string
	cached         *preparedRequest
	recoverHistory bool
}

func (cache *preparedRequestCache) get(selection scheduler.Selection) preparedRequest {
	upstreamModel := optionalModelValue(selection.UpstreamModelID)
	if cache.cached != nil &&
		cache.groupID == selection.GroupID &&
		cache.entryID == selection.EntryID &&
		cache.upstreamModel == upstreamModel {
		return *cache.cached
	}
	cache.cached = nil
	cache.groupID = selection.GroupID
	cache.entryID = selection.EntryID
	cache.upstreamModel = upstreamModel
	prepared := preparedRequest{
		request: cache.parsed, observations: cache.metadata, observationsAvailable: true,
	}
	body, configured, overridden, applied, err := cache.prepareCandidateBody(selection)
	if err != nil {
		prepared.err = err
		cache.cached = &prepared
		return prepared
	}
	prepared.configuredParameters = configured
	prepared.reasoningEffortOverridden = overridden
	if !applied {
		cache.cached = &prepared
		return prepared
	}
	if err := cache.validatePreparedBody(selection, body); err != nil {
		prepared.err = err
		cache.cached = &prepared
		return prepared
	}
	request := &dialect.ParsedRequest{
		Method: cache.parsed.Method, Path: cache.parsed.Path, RawQuery: cache.parsed.RawQuery,
		Header: cache.parsed.Header.Clone(), Body: body,
	}
	prepared.observations, prepared.observationsAvailable = cache.refreshPreparedObservations(request)
	prepared.request = request
	cache.cached = &prepared
	return prepared
}

// prepareCandidateBody applies group overrides (plus request-local recovery
// sanitization) for one candidate. Rebuild each candidate from its own
// overrides, never from a previous group's prepared body. Recovery is
// request-local and invalidates the cache.
func (cache *preparedRequestCache) prepareCandidateBody(
	selection scheduler.Selection,
) (body []byte, configured []string, overridden, applied bool, err error) {
	entryEffort := ""
	for _, model := range selection.Group.Models {
		if selection.EntryID != "" && model.EntryID == selection.EntryID {
			entryEffort = model.ReasoningEffort
			break
		}
	}
	body, configured, overridden, applied, err = prepare.Request(prepare.RequestOptions{
		Rules:        selection.Group.ParameterOverrides,
		Client:       cache.dialect.Protocol(),
		Operation:    cache.metadata.Operation,
		Model:        cache.externalModel,
		Body:         cache.parsed.Body,
		EntryEffort:  entryEffort,
		ClientEffort: cache.metadata.Reasoning.Effort,
	})
	if err != nil {
		return nil, nil, false, false, err
	}
	if cache.recoverHistory {
		if cleaned, _, changed := codexrecovery.Sanitize(body); changed {
			body, applied = cleaned, true
		}
	}
	return body, configured, overridden, applied, nil
}

// validatePreparedBody checks the rewritten body without changing dispatch:
// continuation identity, continuation-token rejection, and size bound, in the
// original order.
func (cache *preparedRequestCache) validatePreparedBody(selection scheduler.Selection, body []byte) error {
	if selection.ChannelID == channel.GeminiInteractions {
		switch cache.metadata.Operation {
		case execution.OperationInteractionsCreate, execution.OperationResponsesCreate:
			var ids struct {
				Interaction string `json:"previous_interaction_id"`
				Response    string `json:"previous_response_id"`
			}
			err := json.Unmarshal(body, &ids)
			parent := ids.Response
			if cache.metadata.Operation == execution.OperationInteractionsCreate {
				parent = ids.Interaction
			}
			if err != nil || parent != cache.metadata.PreviousResponseID {
				return fmt.Errorf("parameter overrides cannot change the admitted continuation ID")
			}
		}
	}
	if cache.dialect.Protocol() == protocol.GeminiInteractions &&
		cache.metadata.Operation == execution.OperationInteractionsCreate {
		if err := dialect.RejectGeminiInteractionsContinuationToken(body); err != nil {
			return err
		}
	}
	if int64(len(body)) > maxRequestBodyBytes {
		return errRequestTooLarge
	}
	return nil
}

// refreshPreparedObservations refreshes only attempt-local observations from
// the rewritten body. Routing metadata stays frozen from the original client
// request; an unavailable observation stays unknown and never blocks dispatch.
func (cache *preparedRequestCache) refreshPreparedObservations(
	request *dialect.ParsedRequest,
) (dialect.RequestMetadata, bool) {
	fallback := dialect.RequestMetadata{ObserveUsage: cache.metadata.ObserveUsage}
	metadata, inspectErr := cache.dialect.InspectRequest(request)
	if inspectErr != nil {
		return fallback, false
	}
	return dialect.RequestMetadata{
		ObserveUsage:     cache.metadata.ObserveUsage,
		PricingMode:      metadata.PricingMode,
		UsageDiagnostics: metadata.UsageDiagnostics,
		Reasoning:        metadata.Reasoning,
	}, true
}

func isSuccessfulUpstreamResponse(result UpstreamResult) bool {
	return result.DispatchState != execution.DispatchLocal &&
		!result.ProviderErrorBeforeCommit && result.HasResponse() &&
		result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices &&
		(result.ExecutionError == nil || !isUpstreamDiagnosticErrorCode(result.ExecutionError.Code))
}

// attemptLoop carries the mutable orchestration state for one request's
// candidate iteration. Frozen inputs come from the admission dispatch.
type attemptLoop struct {
	handler    *Handler
	ginContext *gin.Context
	iterator   *scheduler.Iterator
	limit      int

	dispatch       *requestDispatch
	recorder       *requestRecorder
	quotaAdmission *requestAccessQuotaAdmission

	requestContext         context.Context
	stream                 bool
	operation              execution.Operation
	buffered               bool
	bufferedReplayEligible bool
	bufferedTimeoutFrozen  bool

	attemptSequence  int
	forwardAttempts  int
	lastAttemptIndex int
	deferred         deferredAttempts

	// firstProvider carries the first actually executed Selection so the
	// configured same-provider attempts can replay it before moving on. The
	// replay re-enters the full forward path, so health effects applied to the
	// credential, entry, and group keep gating every repeat.
	firstProvider           *scheduler.Selection
	firstProviderRemaining  int
	firstProviderDisallowed bool

	prepared          *preparedRequestCache
	recoveryUsed      bool
	recoveryNext      *scheduler.Selection
	recoveryRef       state.CredentialRef
	recoveryRejection *deferredAttempt

	loggedOverrideFailures   map[uint]struct{}
	parameterOverrideFailure *reason
	capacityBlocked          bool
	configurationChanged     bool
	retryBudgetPercent       int
	retryToken               *ratelimit.RetryToken
	retryBudgetExhausted     bool
	firstForwardAt           time.Time
	totalDeadline            time.Time
	deadlineCancel           context.CancelFunc
	failoverDeadline         time.Time
}

func newAttemptLoop(
	handler *Handler,
	ginContext *gin.Context,
	iterator *scheduler.Iterator,
	limit int,
	firstProviderAttempts int,
	dispatch *requestDispatch,
	recorder *requestRecorder,
) *attemptLoop {
	requestContext := ginContext.Request.Context()
	buffered := dispatch.metadata.Stream && dispatch.streamMode == streamDeliveryBuffered
	loop := &attemptLoop{
		handler:                handler,
		ginContext:             ginContext,
		iterator:               iterator,
		limit:                  limit,
		dispatch:               dispatch,
		recorder:               recorder,
		quotaAdmission:         dispatch.quotaAdmission,
		requestContext:         requestContext,
		stream:                 dispatch.metadata.Stream,
		operation:              dispatch.metadata.Operation,
		buffered:               buffered,
		firstProviderRemaining: firstProviderAttempts,
		lastAttemptIndex:       -1,
		loggedOverrideFailures: make(map[uint]struct{}),
		retryBudgetPercent:     dispatch.snapshot.Settings.RetryBudgetPercent,
	}
	if buffered {
		loop.bufferedReplayEligible = bufferedStreamReplayEligible(dispatch.parsed, dispatch.dialect)
		loop.requestContext = context.WithValue(
			requestContext,
			bufferedStreamSessionContextKey{},
			&bufferedStreamSession{},
		)
	}
	loop.prepared = &preparedRequestCache{
		dialect:       dispatch.dialect,
		parsed:        dispatch.parsed,
		metadata:      dispatch.metadata,
		externalModel: dispatch.model,
		operation:     loop.operation,
	}
	return loop
}

func (loop *attemptLoop) decisionContextForSelection(selection scheduler.Selection) health.DecisionContext {
	defaultRateLimitCooldown := fixedCooldown
	method := ""
	if loop.dispatch.parsed != nil {
		method = loop.dispatch.parsed.Method
	}
	return health.DecisionContext{
		DefaultRateLimitCooldown: defaultRateLimitCooldown,
		BillingCooldown:          loop.handler.blacklistReleaseDuration(),
		Method:                   method,
		Operation:                loop.operation,
		BufferedReplayEligible:   loop.buffered && loop.bufferedReplayEligible,
	}
}

func (loop *attemptLoop) recordCandidatePreparationFailure(
	selection scheduler.Selection,
	attemptObservations dialect.RequestMetadata,
	attemptObservationsAvailable bool,
	code string,
	summary string,
	scope execution.ErrorScope,
) bool {
	handler := loop.handler
	recorder := loop.recorder
	ginContext := loop.ginContext
	loop.attemptSequence++
	if loop.attemptSequence == 1 {
		if loop.dispatch.metadata.PreviousResponseID != "" {
			recorder.setContinuityHit(true)
		} else {
			recorder.observeAffinityHitComparison(selection)
		}
	}
	updateDebugHeaders(ginContext.Writer.Header(), selection.Group.Name, loop.attemptSequence)
	if recorder != nil {
		recorder.freezeNextAttemptPricing(
			handler.freezeAttemptPricing(
				selection,
				attemptObservations,
				attemptObservationsAvailable,
			),
		)
	}
	attemptStarted := recorder.beforeForward()
	evidence := execution.ErrorEvidence{
		Kind: execution.ErrorKindInternal, OriginHint: execution.ErrorOriginInternal,
		ScopeHint: scope, Code: code, Summary: summary,
	}
	result := UpstreamResult{
		Err:           fmt.Errorf("%w: candidate preparation failed", ErrUpstreamProtocol),
		DispatchState: execution.DispatchNotSent, ExecutionError: &evidence,
		ErrorSummary: summary,
	}
	capture := captureFromContext(ginContext)
	executionRequestID := "untracked"
	if recorder != nil && recorder.requestID != "" {
		executionRequestID = recorder.requestID
	}
	capture.finishPreparationAttempt(CaptureAttemptMetadata{
		AttemptID: executionRequestID + ":" + strconv.Itoa(loop.attemptSequence),
		Sequence:  uint32(loop.attemptSequence),
		Fields: map[string]string{
			"kind":  "forward",
			"phase": "preparation",
			"error": summary,
		},
	}, result.Err)
	attemptCompleted := time.Time{}
	if recorder != nil {
		attemptCompleted = recorder.now()
	}
	attemptNow := handler.now()
	decision := judgeUpstreamResult(
		result,
		attemptNow,
		loop.decisionContextForSelection(selection),
	)
	recordedAttempt := recorder.appendDecisionAttempt(
		selection, result, decision, code, summary, attemptStarted, attemptCompleted,
	)
	loop.lastAttemptIndex = recordedAttempt
	handler.applyGroupDecisionEffectForEntry(selection.Group, selection.CredentialID, 0, selection.EntryID, decision, 0, attemptNow)
	if decision.Effect == health.EffectSkipGroup {
		loop.iterator.SkipGroup(selection.GroupID)
	}
	loop.deferred.transport = &deferredAttempt{
		result: result, decision: decision,
		upstreamModel: optionalModelValue(selection.UpstreamModelID),
		attemptIndex:  recordedAttempt,
	}
	if decision.Retry != health.RetryNone {
		recorder.retryIfAnotherForward(recordedAttempt)
	}
	return decision.Retry != health.RetryNone
}

func (loop *attemptLoop) recordCaptureCandidatePreparationFailure(groupName string, code string, summary string) {
	recorder := loop.recorder
	ginContext := loop.ginContext
	loop.attemptSequence++
	updateDebugHeaders(ginContext.Writer.Header(), groupName, loop.attemptSequence)
	capture := captureFromContext(ginContext)
	executionRequestID := "untracked"
	if recorder != nil && recorder.requestID != "" {
		executionRequestID = recorder.requestID
	}
	evidence := execution.ErrorEvidence{
		Kind: execution.ErrorKindInternal, OriginHint: execution.ErrorOriginInternal,
		ScopeHint: execution.ErrorScopeRequest, Code: code, Summary: summary,
	}
	result := UpstreamResult{
		Err:           fmt.Errorf("%w: candidate preparation failed", ErrUpstreamProtocol),
		DispatchState: execution.DispatchNotSent, ExecutionError: &evidence,
		ErrorSummary: summary,
	}
	capture.finishPreparationAttempt(CaptureAttemptMetadata{
		AttemptID: executionRequestID + ":" + strconv.Itoa(loop.attemptSequence),
		Sequence:  uint32(loop.attemptSequence),
		Fields: map[string]string{
			"kind":  "forward",
			"phase": "preparation",
			"error": summary,
		},
	}, result.Err)
}

// candidateStep is the outcome of pulling the next candidate: yield a
// selection, skip this iteration, or stop the loop entirely.
type candidateStep uint8

const (
	candidateYield candidateStep = iota
	candidateSkip
	candidateExhausted
)

// nextCandidate returns the next selection, honoring the credential-refresh
// replay slot before consulting the iterator.
func (loop *attemptLoop) nextCandidate() (scheduler.Selection, state.CredentialRef, candidateStep) {
	if loop.recoveryNext != nil {
		selection, ref := *loop.recoveryNext, loop.recoveryRef
		loop.recoveryNext = nil
		// Secret/version refresh is not an account change. Resolve the current
		// exact reference, but retain the captured logical identity boundary.
		current, exists := loop.handler.registry.CredentialRef(ref.ID)
		if !exists || current.ID != ref.ID || current.GroupID != ref.GroupID ||
			current.GroupID != selection.GroupID || current.IdentityGeneration != ref.IdentityGeneration ||
			loop.iterator.GroupSkipped(selection.GroupID) || !loop.handler.affinitySelectionAvailable(selection, current) {
			return scheduler.Selection{}, state.CredentialRef{}, candidateExhausted
		}
		return selection, current, candidateYield
	}
	if loop.recoveryRejection != nil {
		// The pinned replay has not reached forwarding. A reference can become
		// stale even after the availability check; preparation/admission may
		// also fail. Preserve the rejection rather than advancing credentials.
		return scheduler.Selection{}, state.CredentialRef{}, candidateExhausted
	}
	if selection, ok := loop.nextFirstProviderCandidate(); ok {
		ref, allowed := loop.dispatch.allowedCredentialRefs[selection.CredentialID]
		if !allowed || ref.GroupID != selection.GroupID {
			loop.firstProviderDisallowed = true
			return scheduler.Selection{}, state.CredentialRef{}, candidateSkip
		}
		return selection, ref, candidateYield
	}
	if loop.firstProvider != nil {
		loop.firstProviderDisallowed = true
	}
	selection, err := loop.iterator.NextCandidate()
	if err != nil {
		return scheduler.Selection{}, state.CredentialRef{}, candidateExhausted
	}
	loop.dispatch.affinity.preferredHealthBypassed = loop.dispatch.affinity.preferredHealthBypassed || loop.iterator.PreferredHealthBypassed()
	candidateRef, allowed := loop.dispatch.allowedCredentialRefs[selection.CredentialID]
	if !allowed || candidateRef.GroupID != selection.GroupID {
		loop.iterator.MarkAttempt(selection)
		return scheduler.Selection{}, state.CredentialRef{}, candidateSkip
	}
	return selection, candidateRef, candidateYield
}

// nextFirstProviderCandidate yields the recorded first Selection while its
// same-provider attempts remain and its health state still allows scheduling.
// A cooled-down or blacklisted credential, a cooled-down or blacklisted entry,
// or a skipped group ends the replay phase and hands control back to the
// normal iterator.
func (loop *attemptLoop) nextFirstProviderCandidate() (scheduler.Selection, bool) {
	if loop.firstProvider == nil || loop.firstProviderRemaining <= 1 || loop.firstProviderDisallowed {
		return scheduler.Selection{}, false
	}
	selection := *loop.firstProvider
	now := loop.handler.now()
	if source, ok := loop.handler.registry.(state.EntryRuntimeSource); ok {
		entry, _ := source.EntryRuntime(state.RouteEntryKey{
			GroupID: selection.GroupID, EntryID: selection.EntryID,
		}, now)
		if entry.RuntimeState(now) != state.EntryRuntimeAvailable {
			return scheduler.Selection{}, false
		}
	}
	if loop.iterator.GroupSkipped(selection.GroupID) {
		return scheduler.Selection{}, false
	}
	candidates := loop.handler.registry.CollectCredentialCandidates([]uint{selection.GroupID}, nil, now)
	if len(candidates) != 1 || candidates[0].ID != selection.CredentialID ||
		loop.handler.registry.CredentialCountsByGroup([]uint{selection.GroupID})[selection.GroupID] != 1 {
		return scheduler.Selection{}, false
	}
	frozenRef, allowed := loop.dispatch.allowedCredentialRefs[selection.CredentialID]
	if !allowed || frozenRef.GroupID != selection.GroupID || candidates[0].IdentityGeneration != frozenRef.IdentityGeneration {
		return scheduler.Selection{}, false
	}
	loop.firstProviderRemaining--
	return selection, true
}

// admitQuota performs the deferred access-quota admission that must happen
// after a candidate is selected but before the first forward. It returns false
// when the request was already completed on the wire.
func (loop *attemptLoop) admitQuota() bool {
	handler := loop.handler
	ginContext := loop.ginContext
	quotaAdmission := loop.quotaAdmission
	if quotaAdmission == nil || quotaAdmission.admitted || handler.accessQuota == nil {
		return true
	}
	var ticket accessquota.Ticket
	var decision accessquota.Decision
	if quotaAdmission.snapshot == nil {
		ticket, decision = handler.accessQuota.Admit(
			quotaAdmission.accessKeyID,
			handler.quotaNow(),
		)
	} else {
		var current bool
		ticket, decision, current = handler.admitAccessQuotaForSnapshot(
			quotaAdmission.snapshot,
			quotaAdmission.accessKeyID,
			handler.quotaNow(),
		)
		if !current {
			handler.completeConfigurationChanged(ginContext, loop.recorder)
			return false
		}
	}
	if !decision.Allowed {
		handler.completeAccessQuotaReason(ginContext, loop.recorder, decision)
		return false
	}
	quotaAdmission.ticket = ticket
	quotaAdmission.admitted = true
	return true
}

// completeExhausted resolves the terminal answer once every candidate is
// spent: deferred fallbacks in precedence order, then the static rejection
// reasons.
