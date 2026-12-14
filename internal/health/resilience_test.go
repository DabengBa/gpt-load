package health

import (
	"gpt-load/internal/execution"
	"net/http"
	"testing"
	"time"
)

func TestResilienceScoped503Cooldown(t *testing.T) {
	now := time.Unix(1700000000, 0)
	for _, scope := range []execution.ErrorScope{execution.ErrorScopeGroup, execution.ErrorScopeModel} {
		t.Run(string(scope), func(t *testing.T) {
			got := JudgeExecution(ExecutionAttempt{DispatchState: execution.DispatchMaybeSent, StatusCode: 503, Now: now, Header: http.Header{"Retry-After": {"30"}}, Evidence: &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP, StatusCode: 503, OriginHint: execution.ErrorOriginUpstream, ScopeHint: scope, ReplaySafety: execution.ReplaySafetyRejectedBeforeProcessing}}, DecisionContext{})
			if got.Scope != scope || got.Effect != EffectCooldownCredential || got.Retry != RetryNextCandidate || !got.CooldownUntil.After(now.Add(30*time.Second)) || got.CooldownUntil.After(now.Add(33*time.Second)) {
				t.Fatalf("decision = %+v", got)
			}
		})
	}
}

func TestResilienceUnknown400AndHeartbeatDoNotRetry(t *testing.T) {
	for _, heartbeat := range []bool{false, true} {
		got := JudgeExecution(ExecutionAttempt{DispatchState: execution.DispatchMaybeSent, StatusCode: 400, BufferedStream: heartbeat, HTTPCommitted: heartbeat, ClientVisibleBytes: 1, Evidence: &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP, StatusCode: 400, ReplaySafety: execution.ReplaySafetyRejectedBeforeProcessing}}, DecisionContext{BufferedReplayEligible: true})
		if got.Retry != RetryNone || got.Effect != EffectNone {
			t.Fatalf("heartbeat=%v: %+v", heartbeat, got)
		}
	}
	got := JudgeExecution(ExecutionAttempt{DispatchState: execution.DispatchMaybeSent, StatusCode: 400}, DecisionContext{})
	if got.Retry != RetryNone || got.Effect != EffectNone {
		t.Fatalf("missing evidence: %+v", got)
	}
}

func TestResilienceProviderClientErrorAnd503Overload(t *testing.T) {
	now := time.Unix(1700000000, 0)
	client := JudgeExecution(ExecutionAttempt{DispatchState: execution.DispatchMaybeSent, StatusCode: 200, BufferedStream: true, HTTPCommitted: true, ClientVisibleBytes: 1, Evidence: &execution.ErrorEvidence{Kind: execution.ErrorKindProvider, StatusCode: 200, Code: "upstream_error", Hint: execution.FailureHintRequestRejected}}, DecisionContext{BufferedReplayEligible: true})
	if client.Retry != RetryNone {
		t.Fatalf("provider client error = %+v", client)
	}
	result := JudgeExecution(ExecutionAttempt{DispatchState: execution.DispatchMaybeSent, StatusCode: 503, Now: now, Header: http.Header{"Retry-After": {"30"}}, Evidence: &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP, StatusCode: 503, Code: "server_is_overloaded", ScopeHint: execution.ErrorScopeGroup, ReplaySafety: execution.ReplaySafetyRejectedBeforeProcessing}}, DecisionContext{})
	if result.Effect != EffectCooldownCredential {
		t.Fatalf("overload = %+v", result)
	}
}
func Test503CooldownCannotGrantReplay(t *testing.T) {
	for _, ws := range []bool{true, false} {
		a := ExecutionAttempt{DispatchState: execution.DispatchMaybeSent, StatusCode: 503, Now: time.Now(), Header: http.Header{"Retry-After": {"30"}}, BufferedStream: !ws, HTTPCommitted: !ws, ClientVisibleBytes: 1, Evidence: &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP, StatusCode: 503, OriginHint: execution.ErrorOriginUpstream, ScopeHint: execution.ErrorScopeGroup, ReplaySafety: execution.ReplaySafetyUnknown}}
		if d := JudgeExecution(a, DecisionContext{WebSocket: ws}); d.Retry != RetryNone {
			t.Errorf("ws=%t unsafe retry: %+v", ws, d)
		}
	}
}
