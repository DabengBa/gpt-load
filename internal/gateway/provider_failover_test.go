package gateway

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/state"
)

const (
	endedSubscription = `{"error":{"type":"permission_error","message":"Your OpenCode Go subscription has ended. Get it back at https://example.com/"}}`
	missingPoolModel  = `{"error":{"type":"invalid_request_error","message":"model 'go/subq-savant-1.4-free' is not available in the configured Go pool"}}`
)

func TestProviderFailoverSubscription(t *testing.T) {
	run := providerRequests(t, 403, endedSubscription, 2, true)
	run("gpt-4o", false, true, 1, 2)
	run("gpt-4o", false, true, 1, 2)
	run("gpt-4o", false, true, 2)
}

func TestProviderFailoverModelPool(t *testing.T) {
	run := providerRequests(t, 404, missingPoolModel, 2, true)
	run("gpt-4o", false, true, 1, 2)
	run("gpt-4o", false, true, 2)
	run("other", false, true, 1)
}

func TestProviderFailoverBoundaries(t *testing.T) {
	for _, tc := range []struct {
		status int
		body   string
	}{
		{400, `{"error":{"type":"invalid_request_error","message":"invalid input"}}`},
		{403, `{"error":{"type":"permission_error","message":"access denied"}}`},
		{404, `{"error":{"message":"path not found"}}`},
		{400, missingPoolModel}, {403, missingPoolModel}, {404, endedSubscription},
	} {
		t.Run(fmt.Sprintf("client-%d", tc.status), func(t *testing.T) {
			run := providerRequests(t, tc.status, tc.body, 2, true)
			for range 3 {
				run("gpt-4o", false, false, 1)
			}
		})
	}
	t.Run("stored subscription", func(t *testing.T) {
		run := providerRequests(t, 403, endedSubscription, 2, true)
		run("gpt-4o", true, false, 1)
		run("gpt-4o", true, false, 1)
		run("gpt-4o", true, true, 2)
	})
	t.Run("stored pool", func(t *testing.T) {
		run := providerRequests(t, 404, missingPoolModel, 2, true)
		run("gpt-4o", true, false, 1)
		run("gpt-4o", true, true, 2)
	})
	t.Run("no budget", func(t *testing.T) { providerRequests(t, 403, endedSubscription, 0, true)("gpt-4o", false, false, 1) })
	t.Run("no alternative", func(t *testing.T) { providerRequests(t, 404, missingPoolModel, 2, false)("gpt-4o", false, false, 1) })
}

func providerRequests(t *testing.T, status int, body string, budget int, backup bool) func(string, bool, bool, ...uint) {
	t.Helper()
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
			return
		}
		if strings.Contains(string(b), `"other"`) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, bufferedResponsesFramingSuccessFixture)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(first.Close)
	// A successful fallback must not pin the next request to the backup.
	noAffinity := config.Settings{state.SettingAffinityEnabled: false}
	groups := []dialectGatewayGroup{{
		id: 1, name: "primary", upstreamURL: first.URL, apiKeys: []string{"sk-primary"}, settings: noAffinity,
		models: []state.ModelConfig{{ID: "gpt-4o", Priority: intPtrForEntryTest(1)}, {ID: "other"}},
	}}
	if backup {
		healthy := newBufferedResponsesFramingUpstream(t, func() string { return bufferedResponsesFramingSuccessFixture })
		groups = append(groups, dialectGatewayGroup{
			id: 2, name: "backup", upstreamURL: healthy.URL, apiKeys: []string{"sk-backup"}, settings: noAffinity,
			models: []state.ModelConfig{{ID: "gpt-4o", Priority: intPtrForEntryTest(2)}},
		})
	}
	f := &capturingExecutionForwarder{delegate: newConcreteTestExecutionForwarder(t)}
	engine, h := newBufferedResponsesFramingRuntime(t, f, budget, groups...)
	return func(model string, store, success bool, want ...uint) {
		t.Helper()
		start := len(f.inputs)
		resp := performBufferedResponsesFramingRequest(t, engine, fmt.Sprintf(`{"model":%q,"input":"hello","stream":true,"store":%t}`, model, store))
		got := f.inputs[start:]
		if len(got) != len(want) {
			t.Fatalf("got %d attempts, want groups %v", len(got), want)
		}
		for i, id := range want {
			if got[i].Group.ID != id {
				t.Fatalf("attempt %d group %d want %d", i, got[i].Group.ID, id)
			}
		}
		if want[0] == 1 && model == "gpt-4o" {
			r := f.results[start]
			if !r.HTTPCommitted || r.PayloadReleased || r.StatusCode != status {
				t.Fatalf("first status=%d committed=%t released=%t", r.StatusCode, r.HTTPCommitted, r.PayloadReleased)
			}
		}
		text := resp.Body.String()
		if success {
			if text != bufferedStreamHeartbeat+bufferedResponsesFramingSuccessFixture {
				t.Fatalf("unexpected stream %q", text)
			}
		} else if !strings.HasPrefix(text, bufferedStreamHeartbeat+"event: error\ndata: ") || !strings.Contains(text, "buffered_stream_failed") {
			t.Fatalf("missing failure envelope: %q", text)
		}
		if status == 404 {
			if until, ok := h.registry.(*state.CredentialRegistry).CredentialCooldownUntil(1); ok && until.After(time.Now()) {
				t.Fatal("model rejection cooled credential")
			}
		}
	}
}

func TestProviderFailoverReplaySafety(t *testing.T) {
	for _, tc := range []struct {
		status   int
		message  string
		category health.FailureCategory
		scope    execution.ErrorScope
	}{
		{403, "Your OpenCode Go subscription has ended.", health.FailureCategoryBilling, execution.ErrorScopeCredential},
		{404, "model 'example' is not available in the configured Go pool", health.FailureCategoryModelUnavailable, execution.ErrorScopeModel},
	} {
		result := UpstreamResult{StatusCode: tc.status, DispatchState: execution.DispatchMaybeSent, BufferedStream: true, Committed: true, HTTPCommitted: true, ClientVisibleBytes: 14,
			ExecutionError: &execution.ErrorEvidence{Kind: execution.ErrorKindHTTP, Summary: tc.message, StatusCode: tc.status}}
		ctx := health.DecisionContext{BufferedReplayEligible: true, Operation: execution.OperationResponsesCreate}
		check := func(want health.RetryDirective) {
			t.Helper()
			d := judgeUpstreamResult(result, time.Now(), ctx)
			if d.Category != tc.category || d.Scope != tc.scope || d.Origin != execution.ErrorOriginUpstream || d.Retry != want {
				t.Fatalf("%d decision %+v; want %s", tc.status, d, want)
			}
		}
		check(health.RetryNextCandidate)
		result.PayloadReleased = true
		check(health.RetryNone)
		result.PayloadReleased = false
		result.ExecutionError.ReplaySafety = execution.ReplaySafetyUnknown
		check(health.RetryNone)
	}
}
