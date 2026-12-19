package gateway

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"gpt-load/internal/dialect"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

func TestRequestRecorderEmitsRetryStopReason(t *testing.T) {
	sink := &recordingRequestLogSink{}
	now := time.Now()
	recorder := newRequestRecorder(sink, "req-1", now, 1, "openai", func() time.Time { return now })
	recorder.setRetryStopReason("retry_budget_exhausted")
	recorder.completeReason(reasonNoCandidate)
	recorder.emit()

	events := sink.snapshot()
	if len(events) != 1 {
		t.Fatalf("events = %d, want 1", len(events))
	}
	if events[0].RetryStopReason != "retry_budget_exhausted" {
		t.Fatalf("retry stop reason = %q, want retry_budget_exhausted", events[0].RetryStopReason)
	}
}

func TestHTTPFiveCandidatesCountRealForwardsAndLimitRetries(t *testing.T) {
	const success = `{"id":"success","object":"chat.completion","model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`
	const hostError = `{"error":{"message":"upstream timed out"}}`
	var mu sync.Mutex
	calls := make([]int, 0, 5)
	groups := make([]dialectGatewayGroup, 5)
	for i := range groups {
		index := i
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			calls = append(calls, index+1)
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			if index < 3 {
				w.WriteHeader(http.StatusBadGateway)
				_, _ = io.WriteString(w, hostError)
				return
			}
			_, _ = io.WriteString(w, success)
		}))
		t.Cleanup(server.Close)
		groups[i] = dialectGatewayGroup{id: uint(i + 1), name: fmt.Sprintf("group-%d", i+1), upstreamURL: server.URL, apiKeys: []string{fmt.Sprintf("sk-%d", i+1)}}
	}
	sink := &recordingRequestLogSink{}
	engine, _ := newDialectGatewayEngineWithRequestLog(t, protocol.OpenAICompletions, "gpt-4o", dialect.NewSet(dialect.NewOpenAI()), newTestExecutionForwarder(t), config.Settings{state.SettingRetryCount: 3, state.SettingRetryBudgetPercent: 100}, sink, groups...)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"ping"}]}`))
	req.Header.Set("Authorization", "Bearer gl-client")
	rec := httptest.NewRecorder()
	engine.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("response = %d %q, want 502", rec.Code, rec.Body.String())
	}
	mu.Lock()
	gotCalls := append([]int(nil), calls...)
	mu.Unlock()
	if len(gotCalls) != 3 || gotCalls[0] != 1 || gotCalls[1] != 2 || gotCalls[2] != 3 {
		t.Fatalf("real upstream calls = %v, want candidates 1-3 only (retry_count=3)", gotCalls)
	}
	events := sink.snapshot()
	if len(events) != 1 || len(events[0].Attempts) != 3 {
		t.Fatalf("events = %d, attempts = %d, want one event with three attempts", len(events), len(events[0].Attempts))
	}
	for i, attempt := range events[0].Attempts {
		if attempt.Sequence != i+1 || attempt.GroupID != uint(i+1) {
			t.Fatalf("attempt %d = %#v, want sequence/group %d", i+1, attempt, i+1)
		}
	}
	raw, err := json.Marshal(events[0])
	if err != nil {
		t.Fatalf("Marshal(event) error = %v", err)
	}
	if !strings.Contains(string(raw), `"RetryStopReason":""`) {
		t.Fatalf("event JSON = %s, want RetryStopReason field for telemetry", raw)
	}
}

func TestHTTPDispatchReasonSummaryExhaustionAndSuccess(t *testing.T) {
	sink := &recordingRequestLogSink{}
	engine, _ := newDialectGatewayEngineWithRequestLog(
		t,
		protocol.OpenAICompletions,
		"gpt-4o",
		dialect.NewSet(dialect.NewOpenAI()),
		newTestExecutionForwarder(t),
		config.Settings{},
		sink,
	)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"missing-model","messages":[{"role":"user","content":"ping"}]}`))
	req.Header.Set("Authorization", "Bearer gl-client")
	rec := httptest.NewRecorder()
	engine.ServeHTTP(rec, req)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("response = %d %q, want 503", rec.Code, rec.Body.String())
	}
	events := sink.snapshot()
	if len(events) != 1 || events[0].DispatchReasonSummary == "" || !strings.Contains(events[0].DispatchReasonSummary, "no_route_target") {
		t.Fatalf("exhaustion event = %+v, want dispatch_reason_summary containing no_route_target", events)
	}

	const okBody = `{"id":"ok","object":"chat.completion","model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, okBody)
	}))
	t.Cleanup(upstream.Close)

	okSink := &recordingRequestLogSink{}
	okEngine, _ := newDialectGatewayEngineWithRequestLog(
		t,
		protocol.OpenAICompletions,
		"gpt-4o",
		dialect.NewSet(dialect.NewOpenAI()),
		newTestExecutionForwarder(t),
		config.Settings{},
		okSink,
		dialectGatewayGroup{id: 1, name: "ok-group", upstreamURL: upstream.URL, apiKeys: []string{"sk-ok"}},
	)
	okReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"ping"}]}`))
	okReq.Header.Set("Authorization", "Bearer gl-client")
	okRec := httptest.NewRecorder()
	okEngine.ServeHTTP(okRec, okReq)
	if okRec.Code != http.StatusOK {
		t.Fatalf("ok response = %d %q, want 200", okRec.Code, okRec.Body.String())
	}
	okEvents := okSink.snapshot()
	if len(okEvents) != 1 || okEvents[0].DispatchReasonSummary != "" {
		t.Fatalf("success event dispatch_reason_summary = %q, want empty", okEvents[0].DispatchReasonSummary)
	}
}
