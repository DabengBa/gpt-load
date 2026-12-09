package bifrost

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"gpt-load/internal/channel"
	"gpt-load/internal/protocol"
)

func TestPreparedOpenRouterResponsesProbeUsesNativeResponses(t *testing.T) {
	const model = "amazon/nova-2-lite-v1"
	var calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Method != http.MethodPost || r.URL.Path != "/api/v1/responses" {
			t.Errorf("upstream target = %s %s, want POST /api/v1/responses", r.Method, r.URL.Path)
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode prepared probe: %v", err)
		}
		if body["model"] != model || body["input"] != "probe question" || body["temperature"] != 0.3 || body["stream"] != false {
			t.Errorf("upstream prepared body = %#v", body)
		}
		if _, present := body["max_output_tokens"]; present {
			t.Errorf("removed max_output_tokens reappeared: %#v", body)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, gatewayProbeResponse(protocol.OpenAIResponses))
	}))
	defer server.Close()

	manager, spec := gatewayProbeForTest(t, channel.OpenRouter, protocol.OpenAIResponses, server.URL+"/api")
	spec.UpstreamModel = model
	spec.ProbePreparedBody = []byte(`{"model":"amazon/nova-2-lite-v1","input":"probe question","temperature":0.3,"stream":false}`)
	spec.ConfiguredParameters = []string{"temperature", "max_output_tokens"}
	result := manager.Execute(t.Context(), spec)
	if err := result.Validate(); err != nil || result.Error != nil || !result.ProbeAnswerPresent || result.ProbeResponseInvalid {
		t.Fatalf("native Responses probe status = %d, error = %+v, answer = %t, invalid = %t, validation = %v, upstream calls = %d",
			result.StatusCode, result.Error, result.ProbeAnswerPresent, result.ProbeResponseInvalid, err, calls.Load())
	}
	if calls.Load() != 1 {
		t.Fatalf("upstream calls = %d, want 1", calls.Load())
	}
}

func TestPreparedGatewayResponsesProbeAcceptsCompletedSSE(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body["temperature"] != 0.3 || body["stream"] != false {
			t.Errorf("prepared request = %#v", body)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(responsesSSEReadyTerminal()))
	}))
	defer server.Close()
	manager, spec := gatewayProbeForTest(t, channel.NewAPI, protocol.OpenAIResponses, server.URL)
	spec.ProbePreparedBody = []byte(`{"model":"probe-upstream","input":[{"role":"user","content":[{"type":"input_text","text":"What is 2 + 2? Please answer briefly."}]}],"max_output_tokens":128,"temperature":0.3,"store":false,"stream":false}`)
	result := manager.Execute(t.Context(), spec)
	if err := result.Validate(); err != nil || result.Error != nil || !result.ProbeAnswerPresent || result.ProbeResponseInvalid {
		t.Fatalf("prepared SSE result = %+v; validation = %v", result, err)
	}
}
