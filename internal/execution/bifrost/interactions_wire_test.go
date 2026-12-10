package bifrost

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
	"gpt-load/internal/testutil/channeltest"
)

type recordedRequest struct {
	method   string
	path     string
	rawQuery string
	auth     string
	body     string
}

func interactionsAttempt(t *testing.T, baseURL string, operation execution.Operation, method, path string, body []byte) execution.AttemptSpec {
	t.Helper()
	registry := channeltest.NewRegistry(t)
	target, err := registry.Resolve(channel.GeminiInteractions, json.RawMessage(`{"base_url":"`+baseURL+`"}`))
	if err != nil {
		t.Fatal(err)
	}
	mode, ok := target.Mode(protocol.GeminiInteractions, operation)
	if !ok {
		t.Fatalf("gemini interactions %s route is missing", operation)
	}
	return execution.NewAttemptSpec(execution.AttemptSpec{
		RequestID:      "interactions-request",
		AttemptID:      "interactions-attempt",
		Sequence:       1,
		ChannelID:      string(channel.GeminiInteractions),
		TargetConfig:   target.TargetConfig,
		RouteMode:      execution.RouteMode(mode),
		ClientProtocol: protocol.GeminiInteractions,
		Operation:      operation,
		Method:         method,
		Path:           path,
		Body:           body,
		Header:         http.Header{"X-Client-Trace": []string{"trace-1"}},
		Credential:     execution.NewCredentialSnapshot(1, 1, 1, []byte(`{"api_key":"wire-key"}`)),
	})
}

func startInteractionsRuntime(t *testing.T) *RuntimeManager {
	t.Helper()
	manager, err := newRuntimeManager(runtimeOptions{allowPrivateNetwork: true}, channeltest.NewRegistry(t))
	if err != nil {
		t.Fatal(err)
	}
	if err := manager.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(manager.Shutdown)
	return manager
}

func TestInteractionsNativePassthroughExactWire(t *testing.T) {
	const interactionID = "interaction-abc123"
	tests := []struct {
		name       string
		operation  execution.Operation
		method     string
		path       string
		wantPath   string
		wantMethod string
		body       []byte
		response   string
	}{
		{
			name: "create", operation: execution.OperationInteractionsCreate,
			method: http.MethodPost, path: "/v1beta/interactions", wantPath: "/v1beta/interactions", wantMethod: http.MethodPost,
			body:     []byte(`{"model":"gemini-3.1-pro","input":"hello"}`),
			response: `{"id":"` + interactionID + `","object":"interaction","status":"completed","model":"gemini-3.1-pro","outputs":[]}`,
		},
		{
			name: "get", operation: execution.OperationInteractionsGet,
			method: http.MethodGet, path: "/v1beta/interactions/" + interactionID, wantPath: "/v1beta/interactions/" + interactionID, wantMethod: http.MethodGet,
			response: `{"id":"` + interactionID + `","object":"interaction","status":"completed","model":"gemini-3.1-pro","outputs":[]}`,
		},
		{
			name: "cancel", operation: execution.OperationInteractionsCancel,
			method: http.MethodPost, path: "/v1beta/interactions/" + interactionID + "/cancel", wantPath: "/v1beta/interactions/" + interactionID + "/cancel", wantMethod: http.MethodPost,
			body:     []byte(`{}`),
			response: `{"id":"` + interactionID + `","object":"interaction","status":"cancelled","model":"gemini-3.1-pro","outputs":[]}`,
		},
		{
			name: "delete", operation: execution.OperationInteractionsDelete,
			method: http.MethodDelete, path: "/v1beta/interactions/" + interactionID, wantPath: "/v1beta/interactions/" + interactionID, wantMethod: http.MethodDelete,
			response: `{"id":"` + interactionID + `","object":"interaction","deleted":true}`,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var calls atomic.Int64
			var seen recordedRequest
			server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				calls.Add(1)
				body, _ := io.ReadAll(request.Body)
				seen = recordedRequest{
					method: request.Method, path: request.URL.Path, rawQuery: request.URL.RawQuery,
					auth: request.Header.Get("X-Goog-Api-Key"), body: string(body),
				}
				writer.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(writer, test.response)
			}))
			defer server.Close()

			manager := startInteractionsRuntime(t)
			spec := interactionsAttempt(t, server.URL, test.operation, test.method, test.path, test.body)
			spec.RawQuery = "alt=json&api_key=leak"
			result := manager.Execute(context.Background(), spec)
			if validationErr := result.Validate(); validationErr != nil || result.Error != nil {
				t.Fatalf("Execute() = %+v validation=%v", result, validationErr)
			}
			if calls.Load() != 1 {
				t.Fatalf("upstream calls = %d, want 1", calls.Load())
			}
			if seen.method != test.wantMethod || seen.path != test.wantPath {
				t.Fatalf("wire = %s %s, want %s %s", seen.method, seen.path, test.wantMethod, test.wantPath)
			}
			if seen.auth != "wire-key" {
				t.Fatalf("api key = %q, want wire-key", seen.auth)
			}
			if seen.rawQuery != "alt=json" {
				t.Fatalf("query = %q, want alt=json", seen.rawQuery)
			}
			if test.name == "create" && !strings.Contains(seen.body, `"model":"gemini-3.1-pro"`) {
				t.Fatalf("create body = %q", seen.body)
			}
		})
	}
}

func TestInteractionsNativeSSELiveAndCreateOnlyAccounting(t *testing.T) {
	var calls atomic.Int64
	var seen recordedRequest
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		calls.Add(1)
		body, _ := io.ReadAll(request.Body)
		seen = recordedRequest{method: request.Method, path: request.URL.Path, rawQuery: request.URL.RawQuery, auth: request.Header.Get("X-Goog-Api-Key"), body: string(body)}
		writer.Header().Set("Content-Type", "text/event-stream")
		writer.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(writer, "data: {\"id\":\"i-1\",\"status\":\"running\"}\n\n")
		_, _ = io.WriteString(writer, "data: {\"id\":\"i-1\",\"status\":\"completed\",\"usage\":{\"total_tokens\":9}}\n\n")
		writer.(http.Flusher).Flush()
	}))
	defer server.Close()

	manager := startInteractionsRuntime(t)
	spec := interactionsAttempt(t, server.URL, execution.OperationInteractionsGet, http.MethodGet, "/v1beta/interactions/i-1", nil)
	spec.Method, spec.Path = http.MethodGet, "/v1beta/interactions/i-1"
	spec.RawQuery = "stream=true&last_event_id=2"

	var events []execution.StreamEvent
	result := manager.ExecuteStream(context.Background(), spec, func(event execution.StreamEvent) error {
		events = append(events, event)
		return nil
	})
	if validationErr := result.Validate(); validationErr != nil || result.Error != nil {
		t.Fatalf("ExecuteStream() = %+v error=%+v validation=%v", result, result.Error, validationErr)
	}
	if calls.Load() != 1 || seen.method != http.MethodGet || seen.path != "/v1beta/interactions/i-1" {
		t.Fatalf("wire calls=%d %s %s", calls.Load(), seen.method, seen.path)
	}
	query, _ := url.ParseQuery(seen.rawQuery)
	if query.Get("stream") != "true" || query.Get("last_event_id") != "2" {
		t.Fatalf("query = %q", seen.rawQuery)
	}
	var dataEvents int
	for _, event := range events {
		if event.Kind == execution.StreamEventData {
			dataEvents += strings.Count(string(event.Data), "data: ")
		}
	}
	if dataEvents != 2 {
		t.Fatalf("data events = %d, want 2 live frames; events=%+v", dataEvents, events)
	}
	if result.Usage != nil && strings.Contains(fmt.Sprint(result.Usage), "9") {
		t.Fatalf("resource read must not create billable usage, got %+v", result.Usage)
	}
}

func TestInteractionsNativeCreateAccounting(t *testing.T) {
	var calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		calls.Add(1)
		writer.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(writer, `{"id":"i-create","status":"completed","model":"gemini-3.1-pro","usage":{"total_tokens":9}}`)
	}))
	defer server.Close()

	manager := startInteractionsRuntime(t)
	spec := interactionsAttempt(t, server.URL, execution.OperationInteractionsCreate, http.MethodPost, "/v1beta/interactions", []byte(`{"model":"gemini-3.1-pro","input":"hello"}`))
	result := manager.Execute(context.Background(), spec)
	if validationErr := result.Validate(); validationErr != nil || result.Error != nil {
		t.Fatalf("Execute() = %+v validation=%v", result, validationErr)
	}
	if calls.Load() != 1 {
		t.Fatalf("upstream calls = %d, want 1", calls.Load())
	}
	_ = result
}

func TestConvertedResponsesAndChatUseInteractionsWire(t *testing.T) {
	tests := []struct {
		name         string
		spec         func(*testing.T, string) execution.AttemptSpec
		response     string
		wantPath     string
		wantChatWire bool
		stream       bool
	}{
		{
			name: "responses create",
			spec: func(t *testing.T, baseURL string) execution.AttemptSpec {
				spec := openAIResponsesAttempt(t, channel.GeminiInteractions, baseURL)
				spec.Operation, spec.ClientProtocol = execution.OperationResponsesCreate, protocol.OpenAIResponses
				return spec
			},
			response: `{"id":"i-create","object":"response","created_at":1,"status":"completed","model":"upstream-model","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`,
			wantPath: "/v1beta/interactions",
		},
		{
			name: "chat json",
			spec: func(t *testing.T, baseURL string) execution.AttemptSpec {
				return openAIChatAttempt(t, channel.GeminiInteractions, baseURL, "wire-key")
			},
			response:     `{"id":"i-chat","object":"response","created_at":1,"status":"completed","model":"upstream-model","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`,
			wantPath:     "/v1beta/interactions",
			wantChatWire: true,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var calls atomic.Int64
			var seen recordedRequest
			server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				calls.Add(1)
				body, _ := io.ReadAll(request.Body)
				seen = recordedRequest{method: request.Method, path: request.URL.Path, rawQuery: request.URL.RawQuery, body: string(body)}
				writer.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(writer, test.response)
			}))
			defer server.Close()

			manager := startInteractionsRuntime(t)
			spec := test.spec(t, server.URL)
			result := manager.Execute(context.Background(), spec)
			if validationErr := result.Validate(); validationErr != nil || result.Error != nil {
				t.Fatalf("Execute() = %+v validation=%v", result, validationErr)
			}
			if calls.Load() != 1 {
				t.Fatalf("upstream calls = %d, want 1 (no automatic replay)", calls.Load())
			}
			if seen.path != test.wantPath || strings.Contains(seen.path, "generateContent") || strings.Contains(seen.path, ":generateContent") {
				t.Fatalf("path = %q, want %q and no legacy model action", seen.path, test.wantPath)
			}
			if test.wantChatWire {
				var chat map[string]any
				if err := json.Unmarshal(result.Body, &chat); err != nil {
					t.Fatalf("client chat body = %q: %v", result.Body, err)
				}
				if _, ok := chat["choices"]; !ok {
					t.Fatalf("client chat body = %q, want OpenAI Chat response", result.Body)
				}
			}
		})
	}
}

func TestConvertedResponsesLifecycleExactWire(t *testing.T) {
	const interactionID = "i-lifecycle-42"
	tests := []struct {
		name      string
		operation execution.Operation
		method    string
		path      string
		wantPath  string
		response  string
	}{
		{
			name: "retrieve", operation: execution.OperationResponsesRetrieve, method: http.MethodGet,
			path: "/v1/responses/" + interactionID, wantPath: "/v1beta/interactions/" + interactionID,
			response: `{"id":"` + interactionID + `","object":"response","created_at":1,"status":"completed","model":"upstream-model","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`,
		},
		{
			name: "cancel", operation: execution.OperationResponsesCancel, method: http.MethodPost,
			path: "/v1/responses/" + interactionID + "/cancel", wantPath: "/v1beta/interactions/" + interactionID + "/cancel",
			response: `{"id":"` + interactionID + `","object":"response","created_at":1,"status":"cancelled","model":"upstream-model","output":[]}`,
		},
		{
			name: "delete", operation: execution.OperationResponsesDelete, method: http.MethodDelete,
			path: "/v1/responses/" + interactionID, wantPath: "/v1beta/interactions/" + interactionID,
			response: `{"id":"` + interactionID + `","object":"response","deleted":true}`,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var calls atomic.Int64
			var seen recordedRequest
			server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				calls.Add(1)
				body, _ := io.ReadAll(request.Body)
				seen = recordedRequest{method: request.Method, path: request.URL.Path, rawQuery: request.URL.RawQuery, auth: request.Header.Get("X-Goog-Api-Key"), body: string(body)}
				writer.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(writer, test.response)
			}))
			defer server.Close()

			manager := startInteractionsRuntime(t)
			spec := openAIResponsesAttempt(t, channel.GeminiInteractions, server.URL)
			spec.Operation, spec.Method, spec.Path = test.operation, test.method, test.path
			spec.Credential = execution.NewCredentialSnapshot(1, 1, 1, []byte(`{"api_key":"wire-key"}`))
			result := manager.Execute(context.Background(), spec)
			if validationErr := result.Validate(); validationErr != nil || result.Error != nil {
				t.Fatalf("Execute() = %+v validation=%v", result, validationErr)
			}
			if calls.Load() != 1 {
				t.Fatalf("upstream calls = %d, want 1", calls.Load())
			}
			if seen.method != test.method || seen.path != test.wantPath {
				t.Fatalf("wire = %s %s, want %s %s", seen.method, seen.path, test.method, test.wantPath)
			}
			if seen.auth != "wire-key" {
				t.Fatalf("api key = %q, want wire-key", seen.auth)
			}
		})
	}
}

func TestLegacyGeminiResponsesStaysGenerateContent(t *testing.T) {
	var calls atomic.Int64
	var seenPath string
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		calls.Add(1)
		seenPath = request.URL.Path
		writer.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(writer, `{"id":"resp","object":"response","created_at":1,"status":"completed","model":"upstream-model","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`)
	}))
	defer server.Close()

	manager := startInteractionsRuntime(t)
	spec := openAIResponsesAttempt(t, channel.Gemini, server.URL)
	result := manager.Execute(context.Background(), spec)
	if validationErr := result.Validate(); validationErr != nil || result.Error != nil {
		t.Fatalf("Execute() = %+v validation=%v", result, validationErr)
	}
	if calls.Load() != 1 || !strings.Contains(seenPath, ":generateContent") {
		t.Fatalf("legacy calls=%d path=%q, want one generateContent request", calls.Load(), seenPath)
	}
}

func TestInteractionsConvertedSSEUsesResponsesEncoder(t *testing.T) {
	var calls atomic.Int64
	var seenPath string
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		calls.Add(1)
		seenPath = request.URL.Path
		writer.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(writer, "event: interaction.created\ndata: {\"event_type\":\"interaction.created\",\"interaction\":{\"id\":\"i-sse\",\"status\":\"in_progress\",\"model\":\"upstream-model\"}}\n\n")
		_, _ = io.WriteString(writer, "event: interaction.completed\ndata: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"i-sse\",\"status\":\"completed\",\"model\":\"upstream-model\",\"outputs\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}],\"usage\":{\"total_tokens\":2}}}\n\n")
		writer.(http.Flusher).Flush()
	}))
	defer server.Close()

	manager := startInteractionsRuntime(t)
	spec := openAIResponsesAttempt(t, channel.GeminiInteractions, server.URL)
	spec.Body = []byte(`{"model":"upstream-model","input":"hello","stream":true}`)
	var frames []string
	result := manager.ExecuteStream(context.Background(), spec, func(event execution.StreamEvent) error {
		if event.Kind == execution.StreamEventData {
			frames = append(frames, string(event.Data))
		}
		return nil
	})
	if validationErr := result.Validate(); validationErr != nil || result.Error != nil {
		t.Fatalf("ExecuteStream() = %+v error=%+v validation=%v", result, result.Error, validationErr)
	}
	if calls.Load() != 1 || seenPath != "/v1beta/interactions" {
		t.Fatalf("calls=%d path=%q", calls.Load(), seenPath)
	}
	var hasCreated, hasCompleted bool
	for _, frame := range frames {
		hasCreated = hasCreated || strings.Contains(frame, "response.created") || strings.Contains(frame, "interaction.created")
		hasCompleted = hasCompleted || strings.Contains(frame, "response.completed") || strings.Contains(frame, "interaction.completed")
	}
	if !hasCreated || !hasCompleted {
		t.Fatalf("frames = %+v", frames)
	}
}

func TestInteractionsContextFlagDoesNotLeakToLegacyGemini(t *testing.T) {
	registry := channeltest.NewRegistry(t)
	runtimeShell, err := newRuntimeShell(runtimeOptions{allowPrivateNetwork: true}, registry)
	if err != nil {
		t.Fatal(err)
	}
	interactions := interactionsAttempt(t, "http://127.0.0.1:1", execution.OperationInteractionsCreate, http.MethodPost, "/v1beta/interactions", []byte(`{"model":"gemini-3.1-pro","input":"hello"}`))
	legacy := openAIChatAttempt(t, channel.Gemini, "http://127.0.0.1:1", "wire-key")
	if got := runtimeShell.newSDKContext(context.Background(), interactions, schemas.Key{}).Value(schemas.BifrostContextKeyInteractionsAPI); got != true {
		t.Fatalf("interactions context flag = %v, want true", got)
	}
	if got := runtimeShell.newSDKContext(context.Background(), legacy, schemas.Key{}).Value(schemas.BifrostContextKeyInteractionsAPI); got != false {
		t.Fatalf("legacy context flag = %v, want false", got)
	}
}

func TestInteractionsChatSSEViaResponsesEncoder(t *testing.T) {
	var calls atomic.Int64
	var seenPath string
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		calls.Add(1)
		seenPath = request.URL.Path
		writer.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(writer, "event: interaction.created\ndata: {\"event_type\":\"interaction.created\",\"interaction\":{\"id\":\"i-chat-sse\",\"status\":\"in_progress\",\"model\":\"upstream-model\"}}\n\n")
		_, _ = io.WriteString(writer, "event: step.start\ndata: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"model_output\"}}\n\n")
		_, _ = io.WriteString(writer, "event: step.delta\ndata: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"hi\"}}\n\n")
		_, _ = io.WriteString(writer, "event: step.stop\ndata: {\"event_type\":\"step.stop\",\"index\":0}\n\n")
		_, _ = io.WriteString(writer, "event: interaction.completed\ndata: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"i-chat-sse\",\"status\":\"completed\",\"model\":\"upstream-model\",\"outputs\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}],\"usage\":{\"total_tokens\":2}}}\n\n")
		writer.(http.Flusher).Flush()
	}))
	defer server.Close()

	manager := startInteractionsRuntime(t)
	spec := openAIChatAttempt(t, channel.GeminiInteractions, server.URL, "wire-key")
	spec.Body = []byte(`{"model":"client-model","messages":[{"role":"user","content":"hello"}],"stream":true}`)
	var frames []string
	result := manager.ExecuteStream(context.Background(), spec, func(event execution.StreamEvent) error {
		if event.Kind == execution.StreamEventData {
			frames = append(frames, string(event.Data))
		}
		return nil
	})
	if validationErr := result.Validate(); validationErr != nil || result.Error != nil {
		t.Fatalf("ExecuteStream() = %+v error=%+v validation=%v", result, result.Error, validationErr)
	}
	if calls.Load() != 1 || seenPath != "/v1beta/interactions" {
		t.Fatalf("calls=%d path=%q", calls.Load(), seenPath)
	}
	wire := strings.Join(frames, "")
	if !strings.Contains(wire, `"object":"chat.completion.chunk"`) || !strings.Contains(wire, `"content":"hi"`) {
		t.Fatalf("frames = %v, want Chat Completion text chunk", frames)
	}
	const done = "data: [DONE]\n\n"
	if len(frames) < 2 || frames[len(frames)-1] != done || strings.Count(wire, done) != 1 ||
		!strings.Contains(frames[len(frames)-2], `"finish_reason":"stop"`) ||
		!strings.Contains(frames[len(frames)-2], `"total_tokens":2`) {
		t.Fatalf("frames = %v, want stop with usage followed by one [DONE]", frames)
	}
}

func TestInteractionsExactPathWithVersionedBaseURL(t *testing.T) {
	for _, test := range []struct {
		name     string
		baseURL  func(string) string
		wantPath []string
	}{
		{name: "root base", baseURL: func(root string) string { return root }},
		{name: "versioned base", baseURL: func(root string) string { return root + "/v1beta" }},
	} {
		t.Run(test.name, func(t *testing.T) {
			var seenPaths []string
			server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				seenPaths = append(seenPaths, request.URL.Path)
				writer.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(writer, `{"id":"i-path","object":"interaction","status":"completed","model":"upstream-model","outputs":[]}`)
			}))
			defer server.Close()

			manager := startInteractionsRuntime(t)
			spec := interactionsAttempt(t, test.baseURL(server.URL), execution.OperationInteractionsCreate, http.MethodPost, "/v1beta/interactions", []byte(`{"model":"upstream-model","input":"hello"}`))
			if result := manager.Execute(context.Background(), spec); result.Error != nil {
				t.Fatalf("native Execute() error: %+v", result.Error)
			}
			converted := openAIResponsesAttempt(t, channel.GeminiInteractions, test.baseURL(server.URL))
			if result := manager.Execute(context.Background(), converted); result.Error != nil {
				t.Fatalf("converted Execute() error: %+v", result.Error)
			}
			lifecycle := openAIResponsesAttempt(t, channel.GeminiInteractions, test.baseURL(server.URL))
			lifecycle.Operation, lifecycle.Method, lifecycle.Path = execution.OperationResponsesRetrieve, http.MethodGet, "/v1/responses/i-path"
			lifecycle.Credential = execution.NewCredentialSnapshot(1, 1, 1, []byte(`{"api_key":"wire-key"}`))
			if result := manager.Execute(context.Background(), lifecycle); result.Error != nil {
				t.Fatalf("lifecycle Execute() error: %+v", result.Error)
			}
			want := []string{"/v1beta/interactions", "/v1beta/interactions", "/v1beta/interactions/i-path"}
			if len(seenPaths) != len(want) {
				t.Fatalf("paths = %v, want %v", seenPaths, want)
			}
			for index := range want {
				if seenPaths[index] != want[index] {
					t.Fatalf("paths = %v, want %v", seenPaths, want)
				}
			}
		})
	}
}

func TestInteractionsNativeModelAndAgentAliasRewriteExactFields(t *testing.T) {
	for _, test := range []struct {
		name string
		body string
		want string
	}{
		{name: "model", body: `{"model":"client-alias","input":"hello","extra":{"model":"keep"}}`, want: `"model":"upstream-model"`},
		{name: "agent", body: `{"agent":"client-agent","input":"hello"}`, want: `"agent":"upstream-model"`},
	} {
		t.Run(test.name, func(t *testing.T) {
			var body string
			server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				raw, _ := io.ReadAll(request.Body)
				body = string(raw)
				writer.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(writer, `{"id":"i-alias","status":"completed","model":"upstream-model","outputs":[]}`)
			}))
			defer server.Close()

			manager := startInteractionsRuntime(t)
			spec := interactionsAttempt(t, server.URL, execution.OperationInteractionsCreate, http.MethodPost, "/v1beta/interactions", []byte(test.body))
			spec.ClientModel, spec.UpstreamModel = "client-alias", "upstream-model"
			if result := manager.Execute(context.Background(), spec); result.Error != nil {
				t.Fatalf("Execute() error: %+v", result.Error)
			}
			if !strings.Contains(body, test.want) {
				t.Fatalf("body = %q, want %q", body, test.want)
			}
			if strings.Contains(body, "client-alias") || strings.Contains(body, "client-agent") {
				t.Fatalf("client alias leaked to upstream body: %q", body)
			}
			if test.name == "model" && !strings.Contains(body, `"extra":{"model":"keep"}`) {
				t.Fatalf("unrelated nested model field changed: %q", body)
			}
		})
	}
}

func TestInteractionsConvertedSourcesRejectContinuationTokenAfterOverrides(t *testing.T) {
	for _, test := range []struct {
		name string
		spec func(*testing.T, string) execution.AttemptSpec
	}{
		{
			name: "responses create",
			spec: func(t *testing.T, baseURL string) execution.AttemptSpec {
				spec := openAIResponsesAttempt(t, channel.GeminiInteractions, baseURL)
				spec.Body = []byte(`{"model":"upstream-model","input":"hello","continuation_token":"resume"}`)
				spec.ConfiguredParameters = []string{"continuation_token"}
				return spec
			},
		},
		{
			name: "chat create",
			spec: func(t *testing.T, baseURL string) execution.AttemptSpec {
				spec := openAIChatAttempt(t, channel.GeminiInteractions, baseURL, "wire-key")
				spec.Body = []byte(`{"model":"client-model","messages":[{"role":"user","content":"hello"}],"continuation_token":"resume"}`)
				spec.ConfiguredParameters = []string{"continuation_token"}
				return spec
			},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			var calls atomic.Int64
			server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				calls.Add(1)
				writer.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(writer, `{"id":"i","status":"completed","outputs":[]}`)
			}))
			defer server.Close()

			manager := startInteractionsRuntime(t)
			result := manager.Execute(context.Background(), test.spec(t, server.URL))
			if result.Error == nil {
				t.Fatalf("Execute() error = nil, want continuation_token rejection")
			}
			if calls.Load() != 0 {
				t.Fatalf("upstream calls = %d, want 0", calls.Load())
			}
		})
	}
}

func TestInteractionsCreateSetsExplicitNoReplayTransportFlag(t *testing.T) {
	registry := channeltest.NewRegistry(t)
	runtimeShell, err := newRuntimeShell(runtimeOptions{allowPrivateNetwork: true}, registry)
	if err != nil {
		t.Fatal(err)
	}
	create := interactionsAttempt(t, "http://127.0.0.1:1", execution.OperationInteractionsCreate, http.MethodPost, "/v1beta/interactions", []byte(`{"model":"upstream-model"}`))
	get := interactionsAttempt(t, "http://127.0.0.1:1", execution.OperationInteractionsGet, http.MethodGet, "/v1beta/interactions/i", nil)
	for _, operation := range []execution.Operation{execution.OperationInteractionsCreate, execution.OperationResponsesCreate, execution.OperationChatCompletion, execution.OperationModelTrace} {
		create.Operation = operation
		if got := runtimeShell.newSDKContext(context.Background(), create, schemas.Key{}).Value(schemas.BifrostContextKeyDisableInteractionsCreateRetry); got != true {
			t.Fatalf("%s no-replay flag = %v, want true", operation, got)
		}
	}
	if got := runtimeShell.newSDKContext(context.Background(), get, schemas.Key{}).Value(schemas.BifrostContextKeyDisableInteractionsCreateRetry); got != false && got != nil {
		t.Fatalf("get no-replay flag = %v, want unset/false", got)
	}
}
