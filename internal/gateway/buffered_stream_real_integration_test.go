package gateway

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
	"gpt-load/internal/telemetry"
)

func TestBufferedUpstreamFailedFailover(t *testing.T) {
	testBufferedRequestError(t, 503, `{"error":{"code":"UPSTREAM_FAILED","type":"invalid_request_error","message":"the upstream failed"}}`, true)
}

func TestBufferedInvalidRequestNoRetry(t *testing.T) {
	testBufferedRequestError(t, 400, `{"error":{"type":"invalid_request_error","message":"invalid parameter"}}`, false)
}

func testBufferedRequestError(t *testing.T, status int, failure string, wantRetry bool) {
	t.Helper()
	var firstCalls, secondCalls atomic.Int32
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		firstCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, failure)
	}))
	defer first.Close()
	second := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		secondCalls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, `data: {"id":"complete","choices":[{"index":0,"delta":{"content":"recovered"},"finish_reason":"stop"}]}

data: [DONE]

`)
	}))
	defer second.Close()
	sink := &recordingRequestLogSink{}
	engine, _ := newDialectGatewayEngineWithRequestLog(t, protocol.OpenAICompletions, "gpt-4o", dialect.NewSet(dialect.NewOpenAI()),
		newTestExecutionForwarder(t), config.Settings{state.SettingRetryCount: 2}, sink,
		dialectGatewayGroup{id: 1, name: "first", upstreamURL: first.URL, apiKeys: []string{"sk-first"}},
		dialectGatewayGroup{id: 2, name: "second", upstreamURL: second.URL, apiKeys: []string{"sk-second"}},
	)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"ping"}]}`))
	req.Header.Set("Authorization", "Bearer gl-client")
	rec := httptest.NewRecorder()
	engine.ServeHTTP(rec, req)
	events := sink.snapshot()
	if firstCalls.Load() != 1 || len(events) != 1 || len(events[0].Attempts) == 0 {
		t.Fatalf("first calls = %d, logs = %+v", firstCalls.Load(), events)
	}
	attempts := events[0].Attempts
	a := attempts[0]
	if a.StatusCode != status || a.WillRetry != wantRetry {
		t.Fatalf("first status=%d category=%s retry=%v, want status=%d retry=%v", a.StatusCode, a.FailureCategory, a.WillRetry, status, wantRetry)
	}
	if !wantRetry {
		if a.FailureCategory != telemetry.FailureCategoryClientError || len(attempts) != 1 || secondCalls.Load() != 0 {
			t.Fatalf("expected client error without failover, got %+v", attempts)
		}
		return
	}
	if a.FailureCategory != telemetry.FailureCategoryUpstreamHost || !a.Committed || len(attempts) != 2 || secondCalls.Load() != 1 || attempts[1].StatusCode != 200 {
		t.Fatalf("expected failover after heartbeat, got %+v", attempts)
	}
	body := rec.Body.String()
	if !strings.HasPrefix(body, ": keep-alive\n\n") || !strings.Contains(body, "recovered") || !strings.Contains(body, "[DONE]") || strings.Contains(body, "error") || strings.Contains(body, "UPSTREAM_FAILED") {
		t.Fatalf("expected only heartbeat and recovered stream, got %q", body)
	}
}

func TestBufferedStreamGeminiInteractionsToolCall(t *testing.T) {
	const toolSSE = `event: interaction.created
data: {"event_type":"interaction.created","interaction":{"id":"i_tool","status":"in_progress","model":"public-model"}}

event: step.start
data: {"event_type":"step.start","index":0,"step":{"type":"function_call","id":"call_story","name":"submit_story","arguments":{}}}

event: step.delta
data: {"event_type":"step.delta","index":0,"delta":{"type":"arguments_delta","arguments":"{\"title\":"}}

event: step.delta
data: {"event_type":"step.delta","index":0,"delta":{"type":"arguments_delta","arguments":"\"Moon\"}"}}

event: step.stop
data: {"event_type":"step.stop","index":0}

`
	const completedSSE = `event: interaction.completed
data: {"event_type":"interaction.completed","interaction":{"id":"i_tool","status":"requires_action","model":"public-model","usage":{"total_input_tokens":4,"total_output_tokens":6,"total_tokens":10}}}

`
	for _, tc := range []struct {
		name     string
		complete bool
	}{
		{name: "completed_with_connection_open", complete: true},
		{name: "eof_after_step_stop"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			releaseUpstream := make(chan struct{})
			upstream := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				if request.Method != http.MethodPost || request.URL.Path != "/v1beta/interactions" {
					t.Errorf("upstream request = %s %s, want POST /v1beta/interactions", request.Method, request.URL.Path)
				}
				writer.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(writer, toolSSE)
				if tc.complete {
					_, _ = io.WriteString(writer, completedSSE)
				}
				writer.(http.Flusher).Flush()
				if tc.complete {
					// Do not supply an upstream EOF while the client reads its stream.
					<-releaseUpstream
				}
			}))
			t.Cleanup(upstream.Close)

			engine, _ := newDialectGatewayEngine(t, protocol.OpenAICompletions, "public-model", dialect.NewSet(dialect.NewOpenAI()),
				dialectGatewayGroup{id: 1, name: "interactions", channelID: channel.GeminiInteractions,
					params: json.RawMessage(`{"base_url":"` + upstream.URL + `"}`), apiKeys: []string{"sk-test"}},
			)
			gateway := httptest.NewServer(engine)
			t.Cleanup(gateway.Close)
			defer close(releaseUpstream)
			request, err := http.NewRequest(http.MethodPost, gateway.URL+"/v1/chat/completions", strings.NewReader(
				`{"model":"public-model","messages":[{"role":"user","content":"Submit a story"}],"stream":true,"tool_choice":"required","tools":[{"type":"function","function":{"name":"submit_story","parameters":{"type":"object","properties":{"title":{"type":"string"}},"required":["title"]}}}]}`,
			))
			if err != nil {
				t.Fatal(err)
			}
			request.Header.Set("Authorization", "Bearer gl-client")
			request.Header.Set("Content-Type", "application/json")
			client := &http.Client{Timeout: 5 * time.Second}
			response, err := client.Do(request)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = response.Body.Close() }()
			body, err := io.ReadAll(response.Body)
			if err != nil {
				t.Fatal(err)
			}
			wire := string(body)
			const done = "data: [DONE]\n\n"
			if response.StatusCode != http.StatusOK || !strings.HasPrefix(wire, ": keep-alive\n\n") {
				t.Fatalf("status = %d, body = %q; want buffered SSE", response.StatusCode, wire)
			}
			if !tc.complete {
				if !strings.Contains(wire, "buffered_stream_failed") || strings.Contains(wire, "[DONE]") || strings.Contains(wire, "chat.completion.chunk") {
					t.Fatalf("body = %q; want buffered failure without partial chunks or [DONE]", wire)
				}
				return
			}
			if !strings.HasSuffix(wire, done) || strings.Count(wire, done) != 1 || strings.Contains(wire, "buffered_stream_failed") {
				t.Fatalf("body = %q; want successful buffered stream ending in one [DONE]", wire)
			}
			var args strings.Builder
			var id, name string
			var last schemas.BifrostChatResponse
			for _, frame := range strings.Split(strings.TrimSuffix(wire, done), "\n\n") {
				payload, ok := strings.CutPrefix(frame, "data: ")
				if !ok {
					continue // Buffered heartbeat.
				}
				last = schemas.BifrostChatResponse{}
				if err := json.Unmarshal([]byte(payload), &last); err != nil {
					t.Fatal(err)
				}
				for _, choice := range last.Choices {
					for _, tool := range choice.Delta.ToolCalls {
						if tool.Index != 0 {
							t.Fatalf("tool index = %d, want 0", tool.Index)
						}
						if tool.ID != nil {
							id = *tool.ID
						}
						if tool.Function.Name != nil {
							name = *tool.Function.Name
						}
						args.WriteString(tool.Function.Arguments)
					}
				}
			}
			if id != "call_story" || name != "submit_story" || args.String() != `{"title":"Moon"}` {
				t.Fatalf("tool call = id %q name %q args %q", id, name, args.String())
			}
			if len(last.Choices) != 1 || last.Choices[0].FinishReason == nil || *last.Choices[0].FinishReason != "tool_calls" ||
				last.Usage == nil || last.Usage.TotalTokens != 10 {
				t.Fatalf("final chunk = %+v; want tool_calls finish with usage before [DONE]", last)
			}
		})
	}
}

func TestBufferedStreamNativeResponsesUnknownFailureRetriesWithoutLeak(t *testing.T) {
	const failedSSE = "event: response.created\n" +
		"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_failed\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"public-model\",\"output\":[]}}\n\n" +
		"event: response.failed\n" +
		"data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp_failed\",\"object\":\"response\",\"status\":\"failed\",\"error\":{\"code\":\"provider_unknown_code\",\"message\":\"first-candidate-secret-failure\"}}}\n\n"
	const successSSE = "event: response.created\n" +
		"data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_second\",\"object\":\"response\",\"created_at\":123,\"status\":\"in_progress\",\"model\":\"public-model\",\"output\":[]}}\n\n" +
		"event: response.output_text.delta\n" +
		"data: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"output_index\":0,\"content_index\":0,\"item_id\":\"msg_second\",\"delta\":\"second-candidate-payload\"}\n\n" +
		"event: response.completed\n" +
		"data: {\"type\":\"response.completed\",\"sequence_number\":2,\"response\":{\"id\":\"resp_second\",\"object\":\"response\",\"created_at\":123,\"status\":\"completed\",\"model\":\"public-model\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n"

	var firstCalls atomic.Int32
	first := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		firstCalls.Add(1)
		writer.Header().Set("Content-Type", "text/event-stream")
		writer.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(writer, failedSSE)
		writer.(http.Flusher).Flush()
	}))
	t.Cleanup(first.Close)

	var secondCalls atomic.Int32
	second := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, _ *http.Request) {
		secondCalls.Add(1)
		writer.Header().Set("Content-Type", "text/event-stream")
		writer.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(writer, successSSE)
		writer.(http.Flusher).Flush()
	}))
	t.Cleanup(second.Close)

	_, firstParams := testChannelConfig(
		t,
		protocol.OpenAIResponses,
		testUpstreamBaseURL(first.URL, protocol.OpenAIResponses),
	)
	_, secondParams := testChannelConfig(
		t,
		protocol.OpenAIResponses,
		testUpstreamBaseURL(second.URL, protocol.OpenAIResponses),
	)
	engine, _ := newDialectGatewayEngine(
		t,
		protocol.OpenAIResponses,
		"public-model",
		dialect.NewSet(dialect.NewOpenAIResponses()),
		dialectGatewayGroup{
			id: 1, name: "responses-first", upstreamURL: first.URL,
			channelID: channel.OpenAI, params: firstParams, apiKeys: []string{"sk-first"},
		},
		dialectGatewayGroup{
			id: 2, name: "responses-second", upstreamURL: second.URL,
			channelID: channel.OpenAI, params: secondParams, apiKeys: []string{"sk-second"},
		},
	)
	gateway := httptest.NewServer(engine)
	t.Cleanup(gateway.Close)

	request, err := http.NewRequest(
		http.MethodPost,
		gateway.URL+"/v1/responses",
		strings.NewReader(`{"model":"public-model","input":"hello","stream":true,"store":false}`),
	)
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Authorization", "Bearer gl-client")
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = response.Body.Close() }()

	if response.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(response.Body)
		t.Fatalf("gateway status = %d body=%q", response.StatusCode, body)
	}
	reader := bufio.NewReader(response.Body)
	if line, err := reader.ReadString('\n'); err != nil || line != ": keep-alive\n" {
		t.Fatalf("first response line = %q, %v; want buffered heartbeat", line, err)
	}
	if line, err := reader.ReadString('\n'); err != nil || line != "\n" {
		t.Fatalf("heartbeat boundary = %q, %v", line, err)
	}
	body, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}

	if firstCalls.Load() != 1 || secondCalls.Load() != 1 {
		t.Fatalf("upstream calls = %d/%d, want first failure plus second candidate", firstCalls.Load(), secondCalls.Load())
	}
	if !bytes.Contains(body, []byte("second-candidate-payload")) {
		t.Fatalf("upstream calls = %d/%d body = %q, want second candidate payload", firstCalls.Load(), secondCalls.Load(), body)
	}
	for _, leaked := range []string{"provider_unknown_code", "first-candidate-secret-failure", "resp_failed"} {
		if bytes.Contains(body, []byte(leaked)) {
			t.Fatalf("failed candidate payload leaked %q: body=%q", leaked, body)
		}
	}
}

func TestBufferedStreamRetriesFirstResponseTimeoutBeforePayloadRelease(t *testing.T) {
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		call := calls.Add(1)
		if call == 1 {
			select {
			case <-request.Context().Done():
			case <-time.After(150 * time.Millisecond):
			}
			return
		}
		writer.Header().Set("Content-Type", "text/event-stream")
		flusher, ok := writer.(http.Flusher)
		if !ok {
			t.Fatal("upstream does not support flushing")
		}
		_, _ = io.WriteString(writer, "data: {\"id\":\"complete\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n")
		_, _ = io.WriteString(writer, "data: {\"id\":\"complete\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
		_, _ = io.WriteString(writer, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer upstream.Close()

	engine, _ := newStreamingGatewayEngine(t,
		streamGatewayGroup{id: 1, name: "timeout-a", upstreamURL: upstream.URL, apiKey: "sk-a", firstByte: 30 * time.Millisecond},
		streamGatewayGroup{id: 2, name: "timeout-b", upstreamURL: upstream.URL, apiKey: "sk-b", firstByte: 200 * time.Millisecond},
	)
	gateway := httptest.NewServer(engine)
	defer gateway.Close()

	request, err := http.NewRequest(http.MethodPost, gateway.URL+"/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Authorization", "Bearer gl-client")
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = response.Body.Close() }()
	body, err := io.ReadAll(response.Body)
	if err != nil {
		t.Fatal(err)
	}
	if response.StatusCode != http.StatusOK {
		t.Fatalf("gateway status = %d body=%q", response.StatusCode, body)
	}
	if calls.Load() != 2 {
		t.Fatalf("upstream calls = %d, want timeout candidate plus backup", calls.Load())
	}
	if !bytes.Contains(body, []byte("complete")) || bytes.Contains(body, []byte("timeout")) {
		t.Fatalf("body = %q, want heartbeat and validated backup attempt", body)
	}
}

func TestBufferedStreamRealHTTPRetriesBeforePayloadRelease(t *testing.T) {
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		call := calls.Add(1)
		writer.Header().Set("Content-Type", "text/event-stream")
		flusher, ok := writer.(http.Flusher)
		if !ok {
			t.Fatal("upstream does not support flushing")
		}
		if call == 1 {
			_, _ = io.WriteString(writer, "data: {\"id\":\"partial\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"leak\"},\"finish_reason\":null}]}\n\n")
			flusher.Flush()
			return
		}
		_, _ = io.WriteString(writer, "data: {\"id\":\"complete\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n")
		_, _ = io.WriteString(writer, "data: {\"id\":\"complete\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
		_, _ = io.WriteString(writer, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer upstream.Close()

	engine, _ := newStreamingGatewayEngine(t,
		streamGatewayGroup{id: 1, name: "buffered-a", upstreamURL: upstream.URL, apiKey: "sk-a"},
		streamGatewayGroup{id: 2, name: "buffered-b", upstreamURL: upstream.URL, apiKey: "sk-b"},
	)
	gateway := httptest.NewServer(engine)
	defer gateway.Close()

	request, err := http.NewRequest(http.MethodPost, gateway.URL+"/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Authorization", "Bearer gl-client")
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = response.Body.Close() }()
	body, err := io.ReadAll(response.Body)
	if err != nil {
		t.Fatal(err)
	}
	if response.StatusCode != http.StatusOK {
		t.Fatalf("gateway status = %d body=%q", response.StatusCode, body)
	}
	if calls.Load() != 2 {
		t.Fatalf("upstream calls = %d, want two candidates", calls.Load())
	}
	if bytes.Contains(body, []byte("partial")) || bytes.Contains(body, []byte("leak")) {
		t.Fatalf("failed attempt payload leaked: %q", body)
	}
	if !bytes.Contains(body, []byte("complete")) || !bytes.Contains(body, []byte(": keep-alive")) {
		t.Fatalf("body = %q, want heartbeat and validated second attempt", body)
	}
	if got := response.Header.Get("Cache-Control"); got != "no-cache, no-transform" {
		t.Fatalf("Cache-Control = %q", got)
	}
	if got := response.Header.Get("X-Accel-Buffering"); got != "no" {
		t.Fatalf("X-Accel-Buffering = %q", got)
	}
}
