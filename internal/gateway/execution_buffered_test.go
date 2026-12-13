package gateway

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"gpt-load/internal/dialect"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

func TestBufferedExecutionAppliesHeaderDefaultsToOutboundRequest(t *testing.T) {
	for _, tc := range []struct {
		name   string
		values []string
		want   string
	}{
		{"missing", nil, "fallback/1.0"}, {"blank", []string{" \t"}, "fallback/1.0"}, {"mixed", []string{"", "client/1.0"}, "client/1.0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.UserAgent() != tc.want || r.Header.Get("X-Injected") != "fallback" {
					t.Errorf("outbound UA=%q injected=%q", r.UserAgent(), r.Header.Get("X-Injected"))
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"provider-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
			}))
			defer upstream.Close()
			engine, _ := newDialectGatewayEngine(t, protocol.OpenAICompletions, "public-model", dialect.NewSet(dialect.NewOpenAI()), dialectGatewayGroup{id: 1, name: "headers", upstreamURL: upstream.URL, apiKeys: []string{"provider-key"}, models: []state.ModelConfig{{ID: "provider-model", Alias: "public-model"}}, headerRules: state.HeaderRules{Default: map[string]string{"User-Agent": "fallback/1.0", "X-Injected": "fallback"}}})
			request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"public-model"}`))
			request.Header.Set("Authorization", "Bearer gl-client")
			for _, v := range tc.values {
				request.Header.Add("User-Agent", v)
			}
			recorder := httptest.NewRecorder()
			engine.ServeHTTP(recorder, request)
			if recorder.Code != http.StatusOK {
				t.Fatalf("status=%d body=%s", recorder.Code, recorder.Body)
			}
		})
	}
}
