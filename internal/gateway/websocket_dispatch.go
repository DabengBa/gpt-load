package gateway

import (
	"gpt-load/internal/execution"
	"gpt-load/internal/metrics"
	"gpt-load/internal/protocol"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"sync"
	"time"
)

type websocketTurnPreparation struct {
	snapshot              *state.ConfigSnapshot
	key                   state.AccessKeyView
	original              websocketRequest
	binding               *websocketBinding
	startedBound          bool
	requiredRef           *state.CredentialRef
	query                 scheduler.Query
	allowedCredentialRefs map[uint]state.CredentialRef
	affinity              requestAffinity
}

func (s *websocketConnection) prepareTurn(turn websocketTurn, recorder *requestRecorder) (websocketTurnPreparation, bool) {
	h := s.handler
	reject := func(value reason) { recorder.completeReason(value); s.emitReason(turn.lane, value) }
	snapshot, key, ok := s.authorizeTurn(turn, recorder)
	if !ok {
		return websocketTurnPreparation{}, false
	}
	original, err := inspectWebsocketRequest(turn.body)
	if err != nil {
		reject(reasonInvalidProtocolRequest)
		return websocketTurnPreparation{}, false
	}
	model := *original.metadata.Model
	recorder.setClientModel(model)
	s.mu.Lock()
	binding := s.binding
	parent, parentFound := s.parents[original.previous]
	s.mu.Unlock()
	startedBound := binding != nil
	if binding != nil {
		currentRef, exists := h.registry.CredentialRef(binding.ref.ID)
		_, ready := h.registry.ActiveEncryptedCredentialDataIfMatch(currentRef)
		group, groupExists := snapshot.Groups[binding.ref.GroupID]
		if groupExists && !group.ResponsesWebsocketEnabled {
			reject(reasonWebsocketDisabled)
			s.cancel()
			return websocketTurnPreparation{}, false
		}
		_, groupAllowed := key.Filters.Groups[binding.ref.GroupID]
		_, protocolAllowed := key.Filters.Protocols[protocol.OpenAIResponses]
		if !exists || !ready || !sameWebsocketIdentity(binding.ref, currentRef) || !groupExists ||
			string(group.ChannelID) != binding.channel ||
			string(group.ResolvedTarget.TargetConfig) != binding.target ||
			(len(key.Filters.Groups) > 0 && !groupAllowed) || (len(key.Filters.Protocols) > 0 && !protocolAllowed) {
			reject(reasonConfigurationChanged)
			s.cancel()
			return websocketTurnPreparation{}, false
		}
	}
	if binding != nil && !binding.capabilities.Supports(original.required) {
		reject(reasonWebsocketCapability)
		return websocketTurnPreparation{}, false
	}
	var requiredRef *state.CredentialRef
	if binding != nil {
		requiredRef = &binding.ref
	}
	if original.previous != "" {
		if parentFound {
			if !parent.complete {
				reject(reasonResponseBindingNotFound)
				return websocketTurnPreparation{}, false
			}
		} else {
			stored, found := h.responseBindings.Lookup(key.ID, original.previous)
			if !found || stored.Protocol == string(protocol.OpenAIResponses) {
				reject(reasonResponseBindingNotFound)
				return websocketTurnPreparation{}, false
			}
			ref := state.CredentialRef{ID: stored.CredentialID, GroupID: stored.GroupID, IdentityGeneration: stored.IdentityGeneration}
			if requiredRef != nil && !sameWebsocketIdentity(*requiredRef, ref) {
				reject(reasonResponseBindingNotFound)
				return websocketTurnPreparation{}, false
			}
			requiredRef = &ref
			original.required.StoredResponses = true
		}
	}
	return s.prepareTurnCandidates(turn, recorder, websocketTurnPreparation{snapshot: snapshot, key: key, original: original, binding: binding, startedBound: startedBound, requiredRef: requiredRef})
}

func (s *websocketConnection) authorizeTurn(turn websocketTurn, recorder *requestRecorder) (*state.ConfigSnapshot, state.AccessKeyView, bool) {
	h := s.handler
	reject := func(value reason) { recorder.completeReason(value); s.emitReason(turn.lane, value) }
	snapshot := h.manager.Current()
	key, authorized := s.authorized(snapshot)
	if !authorized {
		reject(reasonInvalidAccessKey)
		s.cancel()
		return nil, state.AccessKeyView{}, false
	}
	if h.accessQuota != nil {
		decision, current := h.checkAccessQuotaForSnapshot(snapshot, key.ID, h.quotaNow())
		if !current {
			reject(reasonConfigurationChanged)
			return nil, state.AccessKeyView{}, false
		}
		if !decision.Allowed {
			metrics.IncQuotaRejection("budget")
			recorder.completeReason(reasonAccessKeyCostLimitExceeded)
			s.emitAccessQuotaReason(turn.lane, decision)
			return nil, state.AccessKeyView{}, false
		}
	}
	if !h.limiter.Allow(key.ID, key.RPMLimit).Allowed {
		reject(reasonAccessKeyRateLimited)
		return nil, state.AccessKeyView{}, false
	}
	return snapshot, key, true
}

func (s *websocketConnection) prepareTurnCandidates(turn websocketTurn, recorder *requestRecorder, prepared websocketTurnPreparation) (websocketTurnPreparation, bool) {
	h := s.handler
	reject := func(value reason) { recorder.completeReason(value); s.emitReason(turn.lane, value) }
	snapshot, key, original := prepared.snapshot, prepared.key, prepared.original
	binding, startedBound, requiredRef := prepared.binding, prepared.startedBound, prepared.requiredRef
	model := *original.metadata.Model
	query := scheduler.Query{ClientProtocol: protocol.OpenAIResponses, Operation: execution.OperationResponsesCreate, RouteRequirement: execution.RouteRequirementNative, ResponsesStorePreference: original.metadata.ResponsesStorePreference, ExternalModel: original.metadata.Model, AccessKey: key, AllowedCredentialIDs: make(map[uint]struct{})}
	query.ResponsesWebsocket = &original.required
	groups := scheduler.CandidateGroupIDsForQuery(snapshot, query)
	allowedCredentialRefs := make(map[uint]state.CredentialRef)
	for _, ref := range h.registry.CaptureActiveCredentialRefs(groups) {
		group := snapshot.Groups[ref.GroupID]
		if !group.ResolvedTarget.ResponsesWebsocket.Supports(original.required) || (requiredRef != nil && !sameWebsocketIdentity(*requiredRef, ref)) {
			continue
		}
		query.AllowedCredentialIDs[ref.ID] = struct{}{}
		allowedCredentialRefs[ref.ID] = ref
	}
	if len(query.AllowedCredentialIDs) == 0 {
		value := reasonNoCandidate
		if binding == nil {
			// 只有存在匹配模型和访问范围的候选，却缺少所需 WS 能力时才报能力错误。
			capabilityQuery := query
			capabilityQuery.ResponsesWebsocket = nil
			capabilityQuery.RouteRequirement = execution.RouteRequirementAny
			capabilityQuery.ResponsesStorePreference = execution.ResponsesStorePreferenceNone
			for _, ref := range h.registry.CaptureActiveCredentialRefs(scheduler.CandidateGroupIDsForQuery(snapshot, capabilityQuery)) {
				group := snapshot.Groups[ref.GroupID]
				if group.ResponsesWebsocketEnabled && (requiredRef == nil || sameWebsocketIdentity(*requiredRef, ref)) &&
					!group.ResolvedTarget.ResponsesWebsocket.Supports(original.required) {
					value = reasonWebsocketCapability
					break
				}
			}
		}
		if value == reasonNoCandidate {
			iterator := scheduler.NewRecovering(snapshot, h.registry, query, h.newRandom(), h.manager, h.now())
			recorder.setDispatchReasonSummary(iterator.ExplainExhaustion(h.now(), false))
		}
		reject(value)
		return websocketTurnPreparation{}, false
	}
	var affinity requestAffinity
	if original.previous == "" {
		affinity = h.resolveRequestAffinity(
			s.ctx,
			snapshot, recorder.requestID, key.ID, protocol.OpenAIResponses, model,
			execution.OperationResponsesCreate, original.metadata, allowedCredentialRefs,
		)
		query.PreferredCredentialID = affinity.preferredCredentialID
		query.PreferredIdentityGeneration = affinity.preferredIdentityGeneration
		query.PreferredGroupID = affinity.boundTarget.GroupID
		query.PreferredEntryID = affinity.boundTarget.EntryID
		query.PreferredUpstreamModel = affinity.boundTarget.UpstreamModelID
	}
	recorder.setAffinityKey(affinity.displayKey)
	recorder.resolvedAffinityCredentialID = affinity.preferredCredentialID
	recorder.resolvedAffinityTarget = affinity.boundTarget
	recorder.setAffinityObservations(affinity.source, affinity.state)
	if affinity.err != nil {
		reject(reasonAffinityUnavailable)
		s.cancel()
		return websocketTurnPreparation{}, false
	}
	return websocketTurnPreparation{snapshot, key, original, binding, startedBound, requiredRef, query, allowedCredentialRefs, affinity}, true
}

func (s *websocketConnection) executeTurn(turn websocketTurn) {
	h := s.handler
	m := sharedGatewayMetrics()
	started := time.Now()
	m.requestStarted("websocket")
	defer func() { m.requestFinished("websocket", started, time.Now()) }()
	recorder := s.newTurnRecorder(turn)

	admission := requestAccessQuotaAdmission{accessKeyID: s.keyID}
	var finishOnce sync.Once
	finish := func() {
		finishOnce.Do(func() {
			h.settleQuota(&admission, recorder)
			recorder.emit()
		})
	}
	defer finish()

	if s.ctx.Err() != nil {
		recorder.completeCanceled(s.ctx, 0, -1)
		return
	}
	// 首次绑定期间其余流只等待，不提前冻结配置或取得额度 Ticket。
	select {
	case s.bind <- struct{}{}:
	case <-s.ctx.Done():
		recorder.completeCanceled(s.ctx, 0, -1)
		return
	}
	var unlockOnce sync.Once
	unlock := func() { unlockOnce.Do(func() { <-s.bind }) }
	defer unlock()
	if s.ctx.Err() != nil {
		recorder.completeCanceled(s.ctx, 0, -1)
		return
	}
	prepared, ok := s.prepareTurn(turn, recorder)
	if !ok {
		return
	}
	admission.concurrencyLimit = prepared.key.ConcurrencyLimit
	admission.snapshot = prepared.snapshot
	s.runTurnAttempts(turn, prepared, websocketTurnExecution{recorder: recorder, admission: &admission, finish: finish, unlock: unlock})
}
