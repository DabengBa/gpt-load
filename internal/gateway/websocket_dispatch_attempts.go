package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/gorilla/websocket"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/codexrecovery"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/protocol"
	"gpt-load/internal/ratelimit"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"gpt-load/internal/telemetry"
)

type websocketTurnExecution struct {
	recorder  *requestRecorder
	admission *requestAccessQuotaAdmission
	finish    func()
	unlock    func()
}

type websocketAttemptStage uint8

const (
	websocketAttemptProceed websocketAttemptStage = iota
	websocketAttemptContinueLoop
	websocketAttemptReturnFromTurn
)

type websocketCandidate struct {
	selection scheduler.Selection
	ref       state.CredentialRef
	payload   []byte
	effective websocketRequest
}
type websocketTurnAttemptState struct {
	h                          *Handler
	conn                       *websocketConnection
	turn                       websocketTurn
	access                     *requestAccessQuotaAdmission
	allowed                    map[uint]state.CredentialRef
	recorder                   *requestRecorder
	finish, unlock             func()
	requestID                  string
	iterator                   *scheduler.Iterator
	limit                      int
	affinity                   requestAffinity
	original                   websocketRequest
	model                      string
	snapshot                   *state.ConfigSnapshot
	key                        state.AccessKeyView
	query                      scheduler.Query
	binding                    *websocketBinding
	recoveryNext               *scheduler.Selection
	recoveryRef                state.CredentialRef
	recoveryUsed, startedBound bool
	requiredRef                *state.CredentialRef
	rejectAttempt, fail        func()
	paramFailure               *reason
	capacityBlocked            bool
	firstForwardAt             time.Time
	totalDeadline              time.Time
	failoverDeadline           time.Time
	retryToken                 *ratelimit.RetryToken
	retryBudgetExhausted       bool
}
type websocketPreparedAttempt struct {
	candidate   websocketCandidate
	credential  normalizedCredential
	fingerprint string
	input       ForwardInput
	spec        execution.AttemptSpec
	sequence    int
	headerHash  string
	reservation *state.CapacityReservation
	wsResult    execution.WebsocketResult
}
type websocketAttemptInvocation struct {
	candidate         websocketCandidate
	attempt           *websocketPreparedAttempt
	ctx               context.Context
	cancel            context.CancelFunc
	firstByteDeadline time.Time
	newBinding        bool
	forwardAttempts   int
}

func newWebsocketTurnAttemptState(s *websocketConnection, turn websocketTurn, prepared websocketTurnPreparation, turnExecution websocketTurnExecution) *websocketTurnAttemptState {
	return &websocketTurnAttemptState{h: s.handler, conn: s, turn: turn, access: turnExecution.admission, allowed: prepared.allowedCredentialRefs, recorder: turnExecution.recorder, finish: turnExecution.finish, unlock: turnExecution.unlock, requestID: turnExecution.recorder.requestID, snapshot: prepared.snapshot, key: prepared.key, original: prepared.original, binding: prepared.binding, startedBound: prepared.startedBound, requiredRef: prepared.requiredRef, query: prepared.query, affinity: prepared.affinity, model: *prepared.original.metadata.Model, iterator: scheduler.NewRecovering(prepared.snapshot, s.handler.registry, prepared.query, s.handler.newRandom(), s.handler.manager, s.handler.now()), limit: retryAttemptLimit(prepared.snapshot.Settings.RetryCount)}
}
func (st *websocketTurnAttemptState) reject(value reason) {
	st.recorder.completeReason(value)
	st.conn.emitReason(st.turn.lane, value)
}
func (st *websocketTurnAttemptState) recordPreparationFailure(selection scheduler.Selection, ref state.CredentialRef, code, summary string, scope execution.ErrorScope) bool {
	started := st.recorder.beforeForward()
	result := UpstreamResult{DispatchState: execution.DispatchNotSent,
		Err: fmt.Errorf("%w: candidate preparation failed", ErrUpstreamProtocol), ErrorSummary: summary,
		ExecutionError: &execution.ErrorEvidence{Kind: execution.ErrorKindInternal, OriginHint: execution.ErrorOriginInternal,
			ScopeHint: scope, Code: code, Summary: summary}}
	decision := judgeUpstreamResult(result, st.h.now(), health.DecisionContext{Operation: execution.OperationResponsesCreate, Method: http.MethodPost, WebSocket: true})
	index := st.recorder.recordAttempt(selection, nil, result, decision, started, st.recorder.now())
	st.h.applyGroupDecisionEffectForEntry(selection.Group, ref.ID, 0, selection.EntryID, decision, 0, st.h.now())
	if decision.Effect == health.EffectSkipGroup {
		st.iterator.SkipGroup(selection.GroupID)
	}
	st.fail = func() {
		value := transportReason(result)
		st.recorder.completeTransport(value, optionalModelValue(selection.UpstreamModelID), index)
		st.conn.emitReason(st.turn.lane, value)
	}
	if st.binding == nil && st.requiredRef == nil && decision.Retry != health.RetryNone {
		st.recorder.retryIfAnotherForward(index)
		return true
	}
	st.fail()
	return false
}
func (st *websocketTurnAttemptState) nextCandidate(releaseInput *func()) (websocketCandidate, websocketAttemptStage) {
	var candidate websocketCandidate
	var err error
	if st.recoveryNext != nil {
		candidate.selection = *st.recoveryNext
		st.recoveryNext = nil
		current, exists := st.h.registry.CredentialRef(st.recoveryRef.ID)
		if !exists || !sameWebsocketIdentity(current, st.recoveryRef) || st.iterator.GroupSkipped(candidate.selection.GroupID) || !st.h.affinitySelectionAvailable(candidate.selection, current) {
			st.rejectAttempt()
			return candidate, websocketAttemptReturnFromTurn
		}
		candidate.ref = current
	} else {
		candidate.selection, err = st.iterator.NextCandidate()
	}
	if err != nil {
		if st.rejectAttempt != nil {
			st.rejectAttempt()
		} else if st.fail != nil {
			st.fail()
		} else if st.paramFailure != nil {
			st.reject(*st.paramFailure)
		} else if st.capacityBlocked {
			st.reject(reasonScheduleCapacity)
		} else {
			st.reject(reasonNoCandidate)
		}
		return candidate, websocketAttemptReturnFromTurn
	}
	candidateRef, allowed := st.allowed[candidate.selection.CredentialID]
	st.affinity.preferredHealthBypassed = st.affinity.preferredHealthBypassed || st.iterator.PreferredHealthBypassed()
	if !allowed || candidateRef.GroupID != candidate.selection.GroupID {
		st.reject(reasonConfigurationChanged)
		return candidate, websocketAttemptReturnFromTurn
	}
	if candidate.ref.ID == 0 {
		candidate.ref = candidateRef
	}
	payload, effective, err := prepareWebsocketPayload(st.turn.body, st.original, candidate.selection)
	if err != nil {
		if st.binding != nil || st.requiredRef != nil {
			st.reject(reasonParameterOverrideUnavailable)
			return candidate, websocketAttemptReturnFromTurn
		}
		st.paramFailure = &reasonParameterOverrideUnavailable
		st.iterator.SkipGroup(candidate.selection.GroupID)
		return candidate, websocketAttemptContinueLoop
	}
	if st.recoveryUsed {
		if cleaned, _, changed := codexrecovery.Sanitize(payload); changed {
			payload = cleaned
		}
	}
	extraBytes := max(0, len(payload)-len(st.turn.body))
	if !st.conn.reserveInput(extraBytes) {
		st.reject(reason{503, "websocket_input_limit", "WebSocket input limit reached."})
		return candidate, websocketAttemptReturnFromTurn
	}
	var releaseOnce sync.Once
	*releaseInput = func() { releaseOnce.Do(func() { st.conn.reserveInput(-extraBytes) }) }
	if !candidate.selection.ResolvedTarget.ResponsesWebsocket.Supports(effective.required) {
		st.reject(reasonWebsocketCapability)
		return candidate, websocketAttemptReturnFromTurn
	}
	candidate.payload, candidate.effective = payload, effective
	return candidate, websocketAttemptProceed
}
func (st *websocketTurnAttemptState) prepareCredential(candidate websocketCandidate, releaseInput func()) (normalizedCredential, outboundproxy.Effective, string, websocketAttemptStage) {
	var credential normalizedCredential
	var proxy outboundproxy.Effective
	encrypted, ok := st.h.registry.ActiveEncryptedCredentialDataIfMatch(candidate.ref)
	if !ok {
		if st.binding == nil && st.requiredRef == nil {
			st.iterator.MarkAttempt(candidate.selection)
			releaseInput()
			return credential, proxy, "", websocketAttemptContinueLoop
		}
		st.reject(reasonConfigurationChanged)
		return credential, proxy, "", websocketAttemptReturnFromTurn
	}
	plain, err := st.h.encryption.Decrypt(encrypted)
	if err != nil {
		st.iterator.MarkAttempt(candidate.selection)
		if st.recordPreparationFailure(candidate.selection, candidate.ref, "credential_decrypt_failed", "Stored credential could not be decrypted.", execution.ErrorScopeCredential) {
			releaseInput()
			return credential, proxy, "", websocketAttemptContinueLoop
		}
		return credential, proxy, "", websocketAttemptReturnFromTurn
	}
	credential, err = normalizeChannelCredential(st.h.channels, candidate.selection.ChannelID, plain)
	if err != nil {
		st.iterator.MarkAttempt(candidate.selection)
		if st.recordPreparationFailure(candidate.selection, candidate.ref, "credential_normalization_failed", "Stored credential could not be prepared.", execution.ErrorScopeCredential) {
			releaseInput()
			return credential, proxy, "", websocketAttemptContinueLoop
		}
		return credential, proxy, "", websocketAttemptReturnFromTurn
	}
	proxy, fingerprint, err := resolveAttemptProxy(st.h.encryption, candidate.selection.Group.Proxy)
	if err != nil {
		st.iterator.MarkAttempt(candidate.selection)
		if st.recordPreparationFailure(candidate.selection, candidate.ref, "group_proxy_prepare_failed", "Group proxy configuration could not be prepared.", execution.ErrorScopeGroup) {
			releaseInput()
			return credential, proxy, "", websocketAttemptContinueLoop
		}
		return credential, proxy, "", websocketAttemptReturnFromTurn
	}
	return credential, proxy, fingerprint, websocketAttemptProceed
}
func (st *websocketTurnAttemptState) buildAndAdmitAttempt(candidate websocketCandidate, credential normalizedCredential, proxy outboundproxy.Effective, fingerprint string, releaseInput func()) (websocketPreparedAttempt, websocketAttemptStage) {
	var prepared websocketPreparedAttempt
	sequence := len(st.recorder.attempts) + 1
	id := st.requestID
	if id == "" {
		id = "untracked"
	}
	input := st.conn.buildWebsocketAttemptInput(websocketAttemptInputOptions{selection: candidate.selection, ref: candidate.ref, credential: credential, proxy: proxy, fingerprint: fingerprint, payload: candidate.payload, model: st.model, original: st.original, effective: candidate.effective, id: id, sequence: sequence})
	spec, err := newExecutionAttemptSpec(input)
	if err != nil {
		st.reject(reasonInvalidProtocolRequest)
		return prepared, websocketAttemptReturnFromTurn
	}
	headerBytes, err := json.Marshal(spec.Header)
	if err != nil {
		st.reject(reasonInvalidProtocolRequest)
		return prepared, websocketAttemptReturnFromTurn
	}
	headerHash := st.h.encryption.Hash(string(headerBytes))
	if st.binding != nil && (st.binding.target != string(spec.TargetConfig) || st.binding.proxy != fingerprint || st.binding.headers != headerHash || !sameWebsocketIdentity(st.binding.ref, candidate.ref)) {
		st.reject(reasonConfigurationChanged)
		st.conn.cancel()
		return prepared, websocketAttemptReturnFromTurn
	}
	if !st.access.admitted && st.h.accessQuota != nil {
		var decision accessquota.Decision
		var current bool
		st.access.ticket, decision, current = st.h.admitAccessQuotaForSnapshot(st.snapshot, st.key.ID, st.h.quotaNow())
		if !current {
			st.reject(reasonConfigurationChanged)
			return prepared, websocketAttemptReturnFromTurn
		}
		if !decision.Allowed {
			st.recorder.completeReason(reasonAccessKeyCostLimitExceeded)
			st.conn.emitAccessQuotaReason(st.turn.lane, decision)
			return prepared, websocketAttemptReturnFromTurn
		}
		st.access.admitted = true
	}
	reservation, admission := st.h.acquireCapacity(st.snapshot, candidate.selection, candidate.ref, st.affinity)
	if admission != state.CapacityAdmitted {
		releaseInput()
		if admission != state.CapacityFull && admission != state.CapacityRecoveryFull {
			st.reject(reasonConfigurationChanged)
			return prepared, websocketAttemptReturnFromTurn
		}
		st.capacityBlocked = true
		if st.affinity.boundTarget.Valid() && affinityTargetForSelection(candidate.selection, candidate.ref) == st.affinity.boundTarget {
			st.recorder.capacityBlocked = true
		}
		if st.binding != nil || st.requiredRef != nil {
			st.reject(reasonScheduleCapacity)
			return prepared, websocketAttemptReturnFromTurn
		}
		st.iterator.SkipEntry(capacityKey(candidate.selection))
		return prepared, websocketAttemptContinueLoop
	}
	prepared = websocketPreparedAttempt{candidate: candidate, credential: credential, fingerprint: fingerprint, input: input, spec: spec, sequence: sequence, headerHash: headerHash, reservation: reservation}
	return prepared, websocketAttemptProceed
}
func (st *websocketTurnAttemptState) markAttemptCandidate(candidate websocketCandidate) {
	st.iterator.MarkAttempt(candidate.selection)
	st.recorder.setReasoning(candidate.effective.metadata.Reasoning)
	st.recorder.setUsageApplicable(candidate.effective.metadata.ObserveUsage)
	st.recorder.setPricingMode(candidate.effective.metadata.PricingMode)
	st.recorder.setUsageDiagnostics(candidate.effective.metadata.UsageDiagnostics)
	st.recorder.freezeNextAttemptPricing(st.h.freezeAttemptPricing(candidate.selection, candidate.effective.metadata, true))
}
func (st *websocketTurnAttemptState) openForwardContext(candidate websocketCandidate, attempt *websocketPreparedAttempt) (time.Time, context.Context, context.CancelFunc, time.Time, bool, bool) {
	started := st.recorder.beforeForward()
	attempt.input.providerFeedback = newProviderFeedbackMeasurement(st.recorder.now, started)
	ctx := st.conn.ctx
	cancel := func() {}
	if timeout := candidate.selection.Group.Timeouts.Request; timeout > 0 {
		ctx, cancel = context.WithTimeout(ctx, timeout)
	}
	if !st.totalDeadline.IsZero() {
		remaining := st.totalDeadline.Sub(st.h.now())
		parentCancel := cancel
		var deadlineCancel context.CancelFunc
		ctx, deadlineCancel = context.WithTimeout(ctx, remaining)
		cancel = func() { deadlineCancel(); parentCancel() }
	}
	var firstByteDeadline time.Time
	if candidate.selection.Group.Timeouts.FirstByte > 0 {
		firstByteDeadline = time.Now().Add(candidate.selection.Group.Timeouts.FirstByte)
	}
	newBinding := st.binding == nil
	st.affinity.markBoundAttempt(candidate.selection, candidate.ref)
	if st.binding != nil {
		st.unlock()
		return started, ctx, cancel, firstByteDeadline, newBinding, true
	}
	opener, ok := st.h.forwarder.(interface {
		OpenWebsocket(context.Context, ForwardInput) (execution.WebsocketSession, execution.WebsocketResult)
	})
	if !ok {
		return started, ctx, cancel, firstByteDeadline, newBinding, false
	}
	var session execution.WebsocketSession
	// 准入完成后才结束首轮等待；拨号至首事件共用同一首字节期限。
	st.conn.firstRequest.Stop()
	openCtx := ctx
	var openCancel context.CancelFunc
	if !firstByteDeadline.IsZero() {
		openCtx, openCancel = context.WithDeadline(ctx, firstByteDeadline)
	}
	session, attempt.wsResult = opener.OpenWebsocket(openCtx, attempt.input)
	if openCancel != nil {
		openCancel()
	}
	if session != nil {
		st.binding = &websocketBinding{session: session, ref: candidate.ref, channel: string(candidate.selection.ChannelID), target: string(attempt.spec.TargetConfig), proxy: attempt.fingerprint, headers: attempt.headerHash, capabilities: candidate.selection.ResolvedTarget.ResponsesWebsocket}
		st.conn.mu.Lock()
		st.conn.binding = st.binding
		st.conn.mu.Unlock()
		latest := st.h.manager.Current()
		currentKey, authorized := st.conn.authorized(latest)
		if !authorized || !websocketGroupEnabled(latest, currentKey, st.binding.ref.GroupID) {
			_, _ = st.conn.closeWith(websocket.ClosePolicyViolation, reasonWebsocketDisabled.Message)
		}
		if st.binding.capabilities.Multiplex {
			st.unlock()
		}
	} else if attempt.wsResult.Error == nil {
		attempt.wsResult.Error = &execution.ErrorEvidence{Kind: execution.ErrorKindInternal, OriginHint: execution.ErrorOriginInternal, Code: "websocket_session_missing", Summary: "Upstream WebSocket session is unavailable."}
	}
	return started, ctx, cancel, firstByteDeadline, newBinding, true
}
func (st *websocketTurnAttemptState) invokeWebsocketAttempt(invocation websocketAttemptInvocation) UpstreamResult {
	candidate, attempt, ctx, cancel := invocation.candidate, invocation.attempt, invocation.ctx, invocation.cancel
	firstByteDeadline, newBinding, forwardAttempts := invocation.firstByteDeadline, invocation.newBinding, invocation.forwardAttempts
	result := UpstreamResult{DispatchState: attempt.wsResult.DispatchState, Header: attempt.wsResult.Header, ExecutionError: attempt.wsResult.Error, UpstreamProtocol: protocol.OpenAIResponses}
	if st.conn.ctx.Err() != nil {
		result.Err = st.conn.ctx.Err()
		result.ExecutionError = &execution.ErrorEvidence{Kind: execution.ErrorKindCanceled, OriginHint: execution.ErrorOriginDownstream, Code: "websocket_canceled"}
	} else if st.binding == nil {
		result = UpstreamResult{DispatchState: attempt.wsResult.DispatchState, Header: attempt.wsResult.Header, ExecutionError: attempt.wsResult.Error, UpstreamProtocol: protocol.OpenAIResponses}
		if attempt.wsResult.Error != nil {
			result.Err = executionFailureError(ctx, attempt.wsResult.Error)
			result.StatusCode = attempt.wsResult.Error.StatusCode
			result.ErrorSummary = attempt.wsResult.Error.Summary
		}
	} else {
		bufferFirstError := st.startedBound || (newBinding && st.requiredRef == nil && !st.binding.capabilities.Multiplex)
		bufferRecoverableError := !st.startedBound && st.requiredRef == nil && !st.recoveryUsed && forwardAttempts+1 < st.limit
		result = st.conn.runWebsocketAttempt(ctx, websocketAttemptOptions{cancel: cancel, binding: st.binding, lane: st.turn.lane, selection: candidate.selection, ref: candidate.ref, input: attempt.input, body: attempt.spec.Body, recorder: st.recorder, unlock: st.unlock, firstByteDeadline: firstByteDeadline, bufferFirstError: bufferFirstError, bufferRecoverableError: bufferRecoverableError})
	}
	if result.Stream.EndReason == StreamEndNone && result.ExecutionError != nil && result.ExecutionError.Kind == execution.ErrorKindHTTP && st.conn.ctx.Err() == nil {
		// 握手已收到明确 HTTP 拒绝，沿用 HTTP 响应的分类和日志，不能误记为连接失败。
		result.Err = nil
	}
	return result
}

type websocketAttemptData struct {
	started         time.Time
	forwardAttempts int
	newBinding      bool
}
type websocketAttemptOutcome struct {
	candidate       websocketCandidate
	attempt         *websocketPreparedAttempt
	result          UpstreamResult
	decision        health.Decision
	recoverySignal  codexrecovery.Signal
	index           int
	retryableTurn   bool
	newBinding      bool
	forwardAttempts int
}

func (st *websocketTurnAttemptState) processAttemptResult(candidate websocketCandidate, attempt *websocketPreparedAttempt, result UpstreamResult, data websocketAttemptData) *websocketAttemptOutcome {
	decision := judgeUpstreamResult(result, st.h.now(), health.DecisionContext{DefaultRateLimitCooldown: fixedCooldown, Method: http.MethodPost, Operation: execution.OperationResponsesCreate, WebSocket: true})
	if st.original.previous == "" && result.Stream.EndReason == StreamEndCleanEOF &&
		decision.Category == health.FailureCategoryOK {
		st.recorder.observeFinalAffinityOutcome(st.affinity, candidate.selection, candidate.ref)
	}
	for _, name := range []string{"X-Request-Id", "Request-Id", "Openai-Request-Id", "X-Oai-Request-Id"} {
		if value := result.Header.Get(name); value != "" && len(value) <= 1024 {
			result.UpstreamRequestID = st.recorder.redactor.String(value, attempt.credential.secrets...)
			break
		}
	}
	recoverySignal := responsesRecoverySignal(result)
	if st.recoveryUsed && recoverySignal != "" {
		decision.Retry = health.RetryNone
	}
	result.Feedback = providerFeedbackForAttempt(result, decision, attempt.input.providerFeedback, true)
	performanceFault := isSuccessfulPerformanceFault(result, decision)
	if performanceFault {
		st.h.applyPerformanceFeedbackFailure(candidate.selection.Group, candidate.selection.CredentialID, candidate.selection.EntryID, result.StatusCode, st.h.now())
	}
	st.affinity.markBoundProviderFailure(candidate.selection, candidate.ref, result.DispatchState, decision)
	var index int
	if result.Stream.EndReason == StreamEndNone {
		index = st.recorder.recordAttempt(candidate.selection, attempt.credential.secrets, result, decision, data.started, st.recorder.now())
	} else {
		index = st.recorder.recordStreamAttempt(candidate.selection, attempt.credential.secrets, result, decision, data.started, st.recorder.now())
	}
	st.h.applyGroupDecisionEffectForEntry(candidate.selection.Group, candidate.ref.ID, 0, candidate.selection.EntryID, decision, result.StatusCode, st.h.now())
	if decision.Effect == health.EffectSkipGroup {
		st.iterator.SkipGroup(candidate.selection.GroupID)
	}
	st.fail = func() {
		if len(result.Body) > 0 {
			st.unlock()
			if err := st.conn.emit(st.conn.ctx, result.Body); err != nil {
				st.recorder.completeCanceled(st.conn.ctx, result.StatusCode, index)
				return
			}
			st.recorder.completeStream(result, attempt.input.UpstreamModelID, index)
			return
		}
		value := websocketFailureReason(result)
		st.recorder.completeTransport(value, attempt.input.UpstreamModelID, index)
		st.conn.emitReasonUntil(st.turn.lane, value, decision.CooldownUntil)
	}
	if len(result.Body) > 0 || (result.ExecutionError != nil && result.ExecutionError.Kind == execution.ErrorKindHTTP) {
		st.rejectAttempt = st.fail
	}
	if result.Stream.EndReason == StreamEndCleanEOF {
		if !performanceFault {
			st.h.recordCredentialSuccess(candidate.ref.ID, st.h.now())
		}
		st.h.recordEntrySuccess(candidate.selection.GroupID, candidate.selection.EntryID, candidate.ref.ID)
		if st.original.previous == "" && result.Committed && affinityResultSuccessful(result, decision) {
			st.h.recordAffinitySuccess(st.conn.ctx, st.affinity, candidate.selection, candidate.ref)
		}
	}
	retryableTurn := result.DispatchState == execution.DispatchNotSent ||
		(len(result.Body) > 0 && result.Stream.EndReason == StreamEndSSEError)
	return &websocketAttemptOutcome{candidate: candidate, attempt: attempt, result: result, decision: decision, recoverySignal: recoverySignal, index: index, retryableTurn: retryableTurn, newBinding: data.newBinding, forwardAttempts: data.forwardAttempts}
}
func (st *websocketTurnAttemptState) finishRetry(outcome *websocketAttemptOutcome) bool {
	if outcome.recoverySignal != "" && !st.recoveryUsed && !st.startedBound && st.requiredRef == nil &&
		outcome.retryableTurn && !outcome.result.Committed &&
		outcome.decision.Effect == health.EffectNone && outcome.forwardAttempts < st.limit && st.conn.ctx.Err() == nil {
		if _, _, changed := codexrecovery.Sanitize(outcome.candidate.payload); changed {
			st.recoveryUsed = true
			st.recoveryNext, st.recoveryRef = &outcome.candidate.selection, outcome.candidate.ref
			// A serial provider may close after rejection. Never close a
			// multiplex session: unrelated lanes can already be executing.
			if st.binding != nil && !st.binding.capabilities.Multiplex {
				_ = st.binding.session.Close()
				st.conn.mu.Lock()
				st.conn.binding = nil
				st.conn.mu.Unlock()
				st.binding = nil
			}
			st.recorder.retryIfAnotherForward(outcome.index)
			return true
		}
	}
	if outcome.retryableTurn && !outcome.result.Committed && outcome.newBinding &&
		(st.binding == nil || !st.binding.capabilities.Multiplex) && outcome.decision.Retry != health.RetryNone &&
		outcome.forwardAttempts < st.limit && st.requiredRef == nil && st.conn.ctx.Err() == nil {
		if st.binding != nil {
			_ = st.binding.session.Close()
			st.conn.mu.Lock()
			st.conn.binding = nil
			st.conn.mu.Unlock()
			st.binding = nil
		}
		st.recorder.retryIfAnotherForward(outcome.index)
		return true
	}
	return false
}
func (st *websocketTurnAttemptState) finishReconnect(outcome *websocketAttemptOutcome) bool {
	if !outcome.retryableTurn || outcome.result.Committed || !st.startedBound || (outcome.decision.Retry == health.RetryNone && outcome.recoverySignal == "") ||
		st.conn.ctx.Err() != nil || !st.conn.reserveReconnect() {
		return false
	}
	st.unlock()
	if outcome.result.Stream.EndReason == StreamEndNone {
		st.recorder.completeTransport(websocketFailureReason(outcome.result), outcome.attempt.input.UpstreamModelID, outcome.index)
	} else {
		st.recorder.completeStream(outcome.result, outcome.attempt.input.UpstreamModelID, outcome.index)
	}
	st.finish()
	st.conn.requestClientReconnect(st.requestID, string(outcome.decision.RuleID), string(outcome.decision.Retry))
	return true
}
func (st *websocketTurnAttemptState) finishCompletion(outcome *websocketAttemptOutcome) {
	if outcome.result.Committed {
		st.recorder.completeStream(outcome.result, outcome.attempt.input.UpstreamModelID, outcome.index)
	} else if st.conn.ctx.Err() != nil {
		st.recorder.completeCanceled(st.conn.ctx, outcome.result.StatusCode, outcome.index)
	} else if outcome.result.DispatchState == execution.DispatchNotSent && outcome.decision.Retry != health.RetryNone && st.rejectAttempt != nil {
		// 预算耗尽与候选耗尽保持相同优先级，未发送的可重试失败不覆盖上游拒绝。
		st.rejectAttempt()
	} else {
		st.fail()
	}
}
func (s *websocketConnection) runTurnAttempts(turn websocketTurn, prepared websocketTurnPreparation, turnExecution websocketTurnExecution) {
	st := newWebsocketTurnAttemptState(s, turn, prepared, turnExecution)
	defer func() {
		if st.retryToken != nil {
			st.retryToken.Release()
		}
		if st.retryBudgetExhausted {
			st.recorder.setRetryStopReason("retry_budget_exhausted")
		}
		if st.capacityBlocked && st.recorder.outcome.status != telemetry.RequestStatusSuccess {
			recordCapacityBlocked(st.recorder)
		}
	}()
	for forwardAttempts := 0; forwardAttempts < st.limit; {
		if s.ctx.Err() != nil {
			st.recorder.completeCanceled(s.ctx, 0, -1)
			return
		}
		var releaseInput func()
		candidate, candidateStage := st.nextCandidate(&releaseInput)
		if releaseInput != nil {
			// releaseInput may already have been registered while selecting a
			// candidate; keep cleanup in this enclosing scope for every stage,
			// including capability rejection.
			defer releaseInput()
		}
		if candidateStage == websocketAttemptContinueLoop {
			continue
		}
		if candidateStage == websocketAttemptReturnFromTurn {
			return
		}
		credential, proxy, fingerprint, credentialStage := st.prepareCredential(candidate, releaseInput)
		if credentialStage == websocketAttemptContinueLoop {
			continue
		}
		if credentialStage == websocketAttemptReturnFromTurn {
			return
		}
		attempt, attemptStage := st.buildAndAdmitAttempt(candidate, credential, proxy, fingerprint, releaseInput)
		if attemptStage == websocketAttemptContinueLoop {
			continue
		}
		if attemptStage == websocketAttemptReturnFromTurn {
			return
		}
		st.markAttemptCandidate(candidate)
		if st.firstForwardAt.IsZero() {
			now := st.h.now()
			st.firstForwardAt = now
			if timeout := candidate.selection.Group.Timeouts.Request; timeout > 0 {
				deadline := time.Now().Add(timeout)
				if downstream, ok := st.conn.ctx.Deadline(); ok && downstream.Before(deadline) {
					deadline = downstream
				}
				st.totalDeadline = deadline
			}
			if seconds := st.snapshot.Settings.FailoverTimeoutSeconds; seconds > 0 {
				st.failoverDeadline = now.Add(time.Duration(seconds) * time.Second)
			}
		} else if !st.failoverDeadline.IsZero() && !st.h.now().Before(st.failoverDeadline) {
			st.recorder.setRetryStopReason("failover_timeout")
			attempt.reservation.Release()
			releaseInput()
			if st.rejectAttempt != nil {
				st.rejectAttempt()
			} else if st.fail != nil {
				st.fail()
			}
			return
		}
		percent := st.snapshot.Settings.RetryBudgetPercent
		if forwardAttempts > 0 && st.h.retryBudget != nil {
			token, ok := st.h.retryBudget.ReserveExtra(st.model, percent)
			if !ok {
				st.retryBudgetExhausted = true
				attempt.reservation.Release()
				releaseInput()
				if st.rejectAttempt != nil {
					st.rejectAttempt()
				} else if st.fail != nil {
					st.fail()
				}
				return
			}
			st.retryToken = token
		}

		if attempt.sequence == 1 {
			if st.requiredRef != nil || st.binding != nil {
				st.recorder.setContinuityHit(true)
			} else {
				st.recorder.observeAffinityHitComparison(candidate.selection)
			}
		}
		started, ctx, cancel, firstByteDeadline, newBinding, ok := st.openForwardContext(candidate, &attempt)
		if !ok {
			attempt.reservation.Release()
			cancel()
			st.reject(reasonWebsocketCapability)
			return
		}
		result := st.invokeWebsocketAttempt(websocketAttemptInvocation{candidate: candidate, attempt: &attempt, ctx: ctx, cancel: cancel, firstByteDeadline: firstByteDeadline, newBinding: newBinding, forwardAttempts: forwardAttempts})
		cancel()
		releaseInput()
		if result.DispatchState == execution.DispatchNotSent && forwardAttempts == 0 {
			st.firstForwardAt = time.Time{}
			st.totalDeadline = time.Time{}
			st.failoverDeadline = time.Time{}
		}
		if result.DispatchState != execution.DispatchNotSent {
			forwardAttempts++
			if forwardAttempts == 1 && result.DispatchState == execution.DispatchMaybeSent && st.h.retryBudget != nil && percent > 0 {
				st.h.retryBudget.ObserveFirstForward(st.model, percent)
			}
		}
		if st.retryToken != nil {
			if result.DispatchState == execution.DispatchNotSent {
				st.retryToken.Release()
			}
			st.retryToken = nil
		}
		outcome := st.processAttemptResult(candidate, &attempt, result, websocketAttemptData{started: started, forwardAttempts: forwardAttempts, newBinding: newBinding})
		if cycle := attempt.reservation.RecoveryCycle(); cycle != 0 {
			recovery := state.RecoveryOutcomeNeutral
			if st.conn.ctx.Err() == nil && result.Stream.EndReason == StreamEndCleanEOF && outcome.decision.Category == health.FailureCategoryOK {
				recovery = state.RecoveryOutcomeSuccess
			} else if outcome.decision.Effect != health.EffectNone {
				recovery = state.RecoveryOutcomeReisolate
			}
			attempt.reservation.SettleRecovery(state.RecoverySettlement{Cycle: cycle, Outcome: recovery, Now: st.h.now()})
		}
		attempt.reservation.Release()
		if st.finishRetry(outcome) {
			continue
		}
		if st.finishReconnect(outcome) {
			return
		}
		st.finishCompletion(outcome)
		if st.binding != nil {
			st.conn.watchBinding(st.binding)
			st.unlock()
			if outcome.result.DispatchState == execution.DispatchMaybeSent && outcome.result.Stream.EndReason != StreamEndCleanEOF && outcome.result.Stream.EndReason != StreamEndSSEError && outcome.result.Stream.EndReason != StreamEndProviderIncomplete {
				st.conn.cancel()
			}
			select {
			case <-st.binding.session.Done():
				st.conn.cancel()
			default:
			}
		}
		return
	}
}

type websocketAttemptInputOptions struct {
	selection           scheduler.Selection
	ref                 state.CredentialRef
	credential          normalizedCredential
	proxy               outboundproxy.Effective
	fingerprint         string
	payload             []byte
	model               string
	original, effective websocketRequest
	id                  string
	sequence            int
}

func (s *websocketConnection) buildWebsocketAttemptInput(options websocketAttemptInputOptions) ForwardInput {
	selection, ref, credential := options.selection, options.ref, options.credential
	proxy, fingerprint, payload := options.proxy, options.fingerprint, options.payload
	model, original, effective := options.model, options.original, options.effective
	id, sequence := options.id, options.sequence
	parsed := &dialect.ParsedRequest{Method: http.MethodPost, Path: "/v1/responses", RawQuery: s.request.URL.RawQuery, Header: s.request.Header.Clone(), Body: payload}
	// 来源校验属于客户端连接；显式上游 HeaderRules 随后照常应用。
	parsed.Header.Del("Origin")
	input := ForwardInput{
		attemptTarget: attemptTarget{
			Group:             selection.Group,
			APIKey:            credential.apiKey,
			CredentialSecrets: credential.secrets,
			ChannelID:         string(selection.ChannelID),
			UpstreamModelID:   optionalModelValue(selection.UpstreamModelID),
			TargetConfig:      selection.ResolvedTarget.TargetConfig,
			Credential:        execution.NewCredentialSnapshot(ref.ID, ref.Version, ref.IdentityGeneration, credential.payload),
			Proxy:             proxy,
			ProxyFingerprint:  fingerprint,
		},
		attemptIdentity: attemptIdentity{
			RequestID:       id,
			AttemptID:       id + ":" + strconv.Itoa(sequence),
			AttemptSequence: uint32(sequence),
		},
		preparedRoute: preparedRoute{
			Request:                  parsed,
			ExternalModel:            model,
			Operation:                execution.OperationResponsesCreate,
			RouteRequirement:         execution.RouteRequirementNative,
			ResponsesStorePreference: original.metadata.ResponsesStorePreference,
			RouteMode:                execution.RouteNative,
		},
		attemptEffects: attemptEffects{
			Dialect:        dialect.NewOpenAIResponses(),
			ClientProtocol: protocol.OpenAIResponses,
			ObserveUsage:   effective.metadata.ObserveUsage,
		},
	}
	return input
}
