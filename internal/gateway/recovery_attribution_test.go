package gateway

import (
	"testing"
	"time"

	"gpt-load/internal/affinity"
	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/protocol"
	"gpt-load/internal/ratelimit"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/testutil/channeltest"
)

func TestGatewayRecorderEmitsAffinityAttribution(t *testing.T) {
	sink := &recordingRequestLogSink{}
	now := time.Now()
	recorder := newRequestRecorder(sink, "u008-affinity", now, 1, protocol.OpenAICompletions, func() time.Time { return now })
	recorder.outcome.status = telemetry.RequestStatusSuccess
	recorder.setAffinityOutcome("fallback", "capacity")
	recorder.emit()
	events := sink.snapshot()
	if len(events) != 1 {
		t.Fatalf("events = %d, want 1", len(events))
	}
	if events[0].AffinityOutcome != "fallback" || events[0].AffinityFallbackReason != "capacity" {
		t.Fatalf("attribution = %q/%q, want fallback/capacity", events[0].AffinityOutcome, events[0].AffinityFallbackReason)
	}
}

func TestGatewayAffinityOutcomeForAttempt(t *testing.T) {
	bound := affinity.Target{GroupID: 1, CredentialID: 2, IdentityGeneration: 2, EntryID: "e1", UpstreamModelID: "gpt-4o"}
	selection := scheduler.Selection{GroupID: 2, CredentialID: 3, EntryID: "e2", UpstreamModelID: ptrString("gpt-4o")}
	ref := state.CredentialRef{ID: 3, GroupID: 2, IdentityGeneration: 3}
	request := requestAffinity{boundTarget: bound, state: telemetry.AffinityStateHit}

	if outcome, reason := affinityOutcomeForAttempt(request, selection, ref, false); outcome != "fallback" || reason != "target_unavailable" {
		t.Fatalf("binding mismatch = %q/%q, want fallback/target_unavailable", outcome, reason)
	}
	request.boundProviderFailed = true
	if outcome, reason := affinityOutcomeForAttempt(request, selection, ref, false); outcome != "fallback" || reason != "retry" {
		t.Fatalf("retry attribution = %q/%q, want fallback/retry", outcome, reason)
	}
	request.preferredHealthBypassed = true
	if outcome, reason := affinityOutcomeForAttempt(request, selection, ref, false); outcome != "fallback" || reason != "target_unavailable" {
		t.Fatalf("unavailable attribution = %q/%q, want fallback/target_unavailable", outcome, reason)
	}
	if outcome, reason := affinityOutcomeForAttempt(request, selection, ref, true); outcome != "fallback" || reason != "capacity" {
		t.Fatalf("capacity attribution = %q/%q, want fallback/capacity", outcome, reason)
	}
	request.boundTarget = selectionTarget(selection, ref)
	if outcome, reason := affinityOutcomeForAttempt(request, selection, ref, false); outcome != "hit" || reason != "" {
		t.Fatalf("hit attribution = %q/%q, want hit/", outcome, reason)
	}
}

func ptrString(value string) *string { return &value }

func TestGatewaySettleRecoveryBeforeRelease(t *testing.T) {
	now := time.Unix(1700000000, 0)
	manager := state.NewManager()
	snapshot, err := manager.Publish(state.CompileInput{
		ChannelRegistry: channeltest.NewRegistry(t),
		SystemSettings:  config.Settings{state.SettingRecoveryDurationSeconds: 60},
		Groups: []state.GroupConfig{{
			ID: 1, Name: "g1", ChannelID: channel.OpenAI, Enabled: true,
			Models: []state.ModelConfig{{ID: "gpt-4o", EntryID: "e000000000001", ConcurrencyLimit: 1}},
		}},
		Credentials: []state.CredentialConfig{{ID: 1, GroupID: 1, Version: 1, IdentityGeneration: 7, Fingerprint: "credential-1"}},
	})
	if err != nil {
		t.Fatalf("Publish() error = %v", err)
	}
	key := state.RouteEntryKey{GroupID: 1, EntryID: "e000000000001"}
	credential := state.CredentialRuntimeView{ID: 1, GroupID: 1, IdentityGeneration: 7, FailureCount: 1, CooldownUntil: now.Add(-time.Second)}
	entry := state.EntryRuntimeView{Key: key, FailureCount: 1, CooldownUntil: now.Add(-time.Second)}
	reservation, admission := manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now)
	if admission != state.CapacityAdmitted {
		t.Fatalf("admission = %v, want %v", admission, state.CapacityAdmitted)
	}
	loop := &attemptLoop{handler: &Handler{
		manager: manager, registry: state.NewCredentialRegistry(),
		mutations: health.NewMutationCoordinator(), stats: health.NewStatsStore(),
		retryBudget: ratelimit.NewRetryBudget(),
	}, recorder: nil}
	attempt := completedAttempt{
		selection:   scheduler.Selection{GroupID: key.GroupID, EntryID: key.EntryID},
		reservation: reservation,
		result: func() UpstreamResult {
			result := successfulAffinityResult()
			result.DispatchState = execution.DispatchMaybeSent
			return result
		}(),
		decision:  health.Decision{Category: health.FailureCategoryOK, Origin: execution.ErrorOriginUpstream},
		completed: now,
		now:       now,
	}
	loop.settleRecoveryReservation(attempt)
	reservation.Release()
	status := manager.RecoveryStatus(key, now)
	if status.Phase != state.RecoveryPhaseEarly || status.CurrentOccupancy != 0 {
		t.Fatalf("status = %+v, want early phase with no occupancy", status)
	}
}

func TestGatewayGatewayConfigurationPublishesRecoveryCapableSnapshot(t *testing.T) {
	forwarder := &scriptedForwarder{results: successfulAffinityResults(1)}
	engine, registry := newDialectGatewayEngineWithRequestLog(
		t, protocol.OpenAICompletions, "gpt-4o", dialect.NewSet(dialect.NewOpenAI()), forwarder,
		config.Settings{state.SettingRecoveryDurationSeconds: 60}, telemetry.NoopRequestLogSink{},
		dialectGatewayGroup{id: 1, name: "g1", upstreamURL: "https://provider.example/v1", apiKeys: []string{"sk-1"}},
	)
	if engine == nil || registry == nil {
		t.Fatal("gateway engine or registry missing")
	}
}

func selectionTarget(selection scheduler.Selection, ref state.CredentialRef) affinity.Target {
	model := ""
	if selection.UpstreamModelID != nil {
		model = *selection.UpstreamModelID
	}
	return affinity.Target{
		GroupID: selection.GroupID, CredentialID: ref.ID,
		IdentityGeneration: ref.IdentityGeneration, EntryID: selection.EntryID, UpstreamModelID: model,
	}
}
func TestGatewayForwardSettlesProbe(t *testing.T) {
	forwarder := &scriptedForwarder{results: successfulAffinityResults(1)}
	h, m, registry := newHandlerForTest(t, forwarder, "sk-one")
	registry.SetCooldown(1, time.Now().Add(-time.Hour))
	serveAffinityRequest(t, newAffinityTestEngine(t, h), `{"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}]}`)
	if phase := m.RecoveryStatus(state.RouteEntryKey{GroupID: 1}, time.Now()).Phase; phase != state.RecoveryPhaseEarly {
		t.Fatalf("probe phase=%d", phase)
	}
}
