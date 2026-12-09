package dialect

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
)

func TestGeminiInteractionsInspectRequestCreate(t *testing.T) {
	tests := []struct {
		name          string
		body          string
		wantModel     *string
		wantStream    bool
		wantStorePref execution.ResponsesStorePreference
		wantRoute     execution.RouteRequirement
		wantPrevious  string
		wantErr       bool
	}{
		{
			name:          "model create",
			body:          `{"model":"gemini-2.5-flash","input":[],"store":false}`,
			wantModel:     stringPointer("gemini-2.5-flash"),
			wantStorePref: execution.ResponsesStorePreferenceNone,
			wantRoute:     execution.RouteRequirementAny,
		},
		{
			name:          "agent create without model",
			body:          `{"agent":"deep-research-1","input":[],"store":false}`,
			wantModel:     stringPointer("deep-research-1"),
			wantStorePref: execution.ResponsesStorePreferenceRequireStored,
			wantRoute:     execution.RouteRequirementNative,
		},
		{
			name:          "previous interaction",
			body:          `{"model":"gemini-2.5-flash","previous_interaction_id":"interaction_123"}`,
			wantModel:     stringPointer("gemini-2.5-flash"),
			wantPrevious:  "interaction_123",
			wantStorePref: execution.ResponsesStorePreferenceRequireStored,
			wantRoute:     execution.RouteRequirementNative,
		},
		{
			name:          "stream from body",
			body:          `{"model":"gemini-2.5-flash","stream":true,"store":false}`,
			wantModel:     stringPointer("gemini-2.5-flash"),
			wantStream:    true,
			wantStorePref: execution.ResponsesStorePreferenceNone,
			wantRoute:     execution.RouteRequirementAny,
		},
		{name: "missing model and agent", body: `{"input":[]}`, wantErr: true},
		{name: "both model and agent", body: `{"model":"gemini-2.5-flash","agent":"deep-research-1"}`, wantErr: true},
		{name: "empty agent", body: `{"agent":"  "}`, wantErr: true},
		{name: "continuation token", body: `{"model":"gemini-2.5-flash","continuation_token":"secret"}`, wantErr: true},
		{name: "continuation token with previous interaction", body: `{"model":"gemini-2.5-flash","previous_interaction_id":"interaction_123","continuation_token":"secret"}`, wantErr: true},
		{name: "duplicate model", body: `{"model":"gemini-2.5-flash","model":"gemini-2.5-pro"}`, wantErr: true},
		{name: "invalid stream", body: `{"model":"gemini-2.5-flash","stream":"true"}`, wantErr: true},
	}

	dialect := NewGeminiInteractions()
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			metadata, err := dialect.InspectRequest(&ParsedRequest{
				Method: http.MethodPost,
				Path:   geminiInteractionsPath,
				Body:   []byte(test.body),
			})
			if test.wantErr {
				if err == nil {
					t.Fatalf("InspectRequest(%s) succeeded, want error; metadata=%+v", test.body, metadata)
				}
				return
			}
			if err != nil {
				t.Fatalf("InspectRequest(%s): %v", test.body, err)
			}
			if got := dialect.Protocol(); got != protocol.GeminiInteractions {
				t.Fatalf("Protocol() = %q, want %q", got, protocol.GeminiInteractions)
			}
			if metadata.Operation != execution.OperationInteractionsCreate {
				t.Fatalf("operation = %q, want %q", metadata.Operation, execution.OperationInteractionsCreate)
			}
			if !stringPointerEqual(metadata.Model, test.wantModel) {
				t.Fatalf("model = %v, want %v", metadata.Model, test.wantModel)
			}
			if metadata.Stream != test.wantStream {
				t.Fatalf("stream = %t, want %t", metadata.Stream, test.wantStream)
			}
			if metadata.PreviousResponseID != test.wantPrevious {
				t.Fatalf("previous response ID = %q, want %q", metadata.PreviousResponseID, test.wantPrevious)
			}
			if metadata.ResponsesStorePreference != test.wantStorePref {
				t.Fatalf("store preference = %q, want %q", metadata.ResponsesStorePreference, test.wantStorePref)
			}
			if metadata.RouteRequirement != test.wantRoute {
				t.Fatalf("route requirement = %q, want %q", metadata.RouteRequirement, test.wantRoute)
			}
			if !metadata.ObserveUsage {
				t.Fatal("create request must observe upstream usage")
			}
		})
	}
}

func TestGeminiInteractionsInspectRequestResourceOperations(t *testing.T) {
	tests := []struct {
		name       string
		method     string
		path       string
		rawQuery   string
		wantOp     execution.Operation
		wantID     string
		wantStream bool
		wantErr    bool
	}{
		{
			name:   "retrieve",
			method: http.MethodGet,
			path:   "/v1beta/interactions/interaction_123",
			wantOp: execution.OperationInteractionsGet,
			wantID: "interaction_123",
		},
		{
			name:       "retrieve live stream",
			method:     http.MethodGet,
			path:       "/v1beta/interactions/interaction_123",
			rawQuery:   "stream=true&last_event_id=evt_5",
			wantOp:     execution.OperationInteractionsGet,
			wantID:     "interaction_123",
			wantStream: true,
		},
		{
			name:     "retrieve stream false",
			method:   http.MethodGet,
			path:     "/v1beta/interactions/interaction_123",
			rawQuery: "stream=false",
			wantOp:   execution.OperationInteractionsGet,
			wantID:   "interaction_123",
		},
		{
			name:   "cancel",
			method: http.MethodPost,
			path:   "/v1beta/interactions/interaction_123/cancel",
			wantOp: execution.OperationInteractionsCancel,
			wantID: "interaction_123",
		},
		{
			name:   "delete",
			method: http.MethodDelete,
			path:   "/v1beta/interactions/interaction_123",
			wantOp: execution.OperationInteractionsDelete,
			wantID: "interaction_123",
		},
		{
			name:     "duplicate stream query",
			method:   http.MethodGet,
			path:     "/v1beta/interactions/interaction_123",
			rawQuery: "stream=true&stream=false",
			wantErr:  true,
		},
		{
			name:     "unknown stream query value",
			method:   http.MethodGet,
			path:     "/v1beta/interactions/interaction_123",
			rawQuery: "stream=1",
			wantErr:  true,
		},
		{name: "missing resource ID", method: http.MethodGet, path: "/v1beta/interactions/", wantErr: true},
		{name: "unsupported method", method: http.MethodPut, path: "/v1beta/interactions/interaction_123", wantErr: true},
		{name: "unsupported subresource", method: http.MethodGet, path: "/v1beta/interactions/interaction_123/unknown", wantErr: true},
	}

	dialect := NewGeminiInteractions()
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			metadata, err := dialect.InspectRequest(&ParsedRequest{
				Method:   test.method,
				Path:     test.path,
				RawQuery: test.rawQuery,
			})
			if test.wantErr {
				if err == nil {
					t.Fatalf("InspectRequest(%s %s) succeeded, want error; metadata=%+v", test.method, test.path, metadata)
				}
				return
			}
			if err != nil {
				t.Fatalf("InspectRequest(%s %s): %v", test.method, test.path, err)
			}
			if metadata.Operation != test.wantOp {
				t.Fatalf("operation = %q, want %q", metadata.Operation, test.wantOp)
			}
			if metadata.ResponseResourceID != test.wantID {
				t.Fatalf("resource ID = %q, want %q", metadata.ResponseResourceID, test.wantID)
			}
			if metadata.Stream != test.wantStream {
				t.Fatalf("stream = %t, want %t", metadata.Stream, test.wantStream)
			}
			if metadata.Model != nil {
				t.Fatalf("model = %v, want nil for resource operation", metadata.Model)
			}
			if metadata.RouteRequirement != execution.RouteRequirementNative {
				t.Fatalf("route requirement = %q, want %q", metadata.RouteRequirement, execution.RouteRequirementNative)
			}
		})
	}
}

func TestGeminiInteractionsInspectStorePolicy(t *testing.T) {
	tests := []struct {
		name          string
		body          string
		wantRoute     execution.RouteRequirement
		wantStorePref execution.ResponsesStorePreference
		wantErr       bool
	}{
		{
			name:          "store omitted",
			body:          `{"model":"gemini-2.5-flash","input":[]}`,
			wantRoute:     execution.RouteRequirementAny,
			wantStorePref: execution.ResponsesStorePreferencePreferStored,
		},
		{
			name:          "store true",
			body:          `{"model":"gemini-2.5-flash","store":true}`,
			wantRoute:     execution.RouteRequirementAny,
			wantStorePref: execution.ResponsesStorePreferencePreferStored,
		},
		{
			name:          "store false",
			body:          `{"model":"gemini-2.5-flash","store":false}`,
			wantRoute:     execution.RouteRequirementAny,
			wantStorePref: execution.ResponsesStorePreferenceNone,
		},
		{
			name:          "agent requires stored upstream",
			body:          `{"agent":"deep-research-1","store":false}`,
			wantRoute:     execution.RouteRequirementNative,
			wantStorePref: execution.ResponsesStorePreferenceRequireStored,
		},
		{name: "invalid store", body: `{"model":"gemini-2.5-flash","store":"false"}`, wantErr: true},
	}
	dialect := NewGeminiInteractions()
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			metadata, err := dialect.InspectRequest(&ParsedRequest{
				Method: http.MethodPost,
				Path:   geminiInteractionsPath,
				Body:   []byte(test.body),
			})
			if test.wantErr {
				if err == nil {
					t.Fatalf("InspectRequest(%s) succeeded, want error", test.body)
				}
				return
			}
			if err != nil {
				t.Fatalf("InspectRequest(%s): %v", test.body, err)
			}
			if metadata.RouteRequirement != test.wantRoute || metadata.ResponsesStorePreference != test.wantStorePref {
				t.Fatalf("route/store = %q/%q, want %q/%q", metadata.RouteRequirement, metadata.ResponsesStorePreference, test.wantRoute, test.wantStorePref)
			}
		})
	}
}

func TestGeminiInteractionsInspectRejectsContinuationTokenWithOverrides(t *testing.T) {
	body, err := json.Marshal(map[string]any{
		"model":                   "gemini-2.5-flash",
		"previous_interaction_id": "interaction_123",
		"continuation_token":      "encoded-resume",
		"generation_config":       map[string]any{"temperature": 0.1},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = NewGeminiInteractions().InspectRequest(&ParsedRequest{
		Method: http.MethodPost,
		Path:   geminiInteractionsPath,
		Body:   body,
	})
	if err == nil || !strings.Contains(err.Error(), "continuation_token") {
		t.Fatalf("error = %v, want continuation_token rejection", err)
	}
}

func TestRejectGeminiInteractionsContinuationTokenAfterOverrides(t *testing.T) {
	tests := []struct {
		name    string
		body    string
		wantErr bool
	}{
		{name: "clean body", body: `{"model":"gemini-2.5-flash","store":false}`},
		{name: "literal token", body: `{"model":"gemini-2.5-flash","continuation_token":"secret"}`, wantErr: true},
		{name: "token after simulated overrides", body: `{"model":"gemini-2.5-flash","previous_interaction_id":"interaction_123","continuation_token":"secret"}`, wantErr: true},
		{name: "case variant after overrides", body: `{"model":"gemini-2.5-flash","Continuation_Token":"secret"}`, wantErr: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := RejectGeminiInteractionsContinuationToken([]byte(test.body))
			if test.wantErr && err == nil {
				t.Fatalf("RejectGeminiInteractionsContinuationToken(%s) succeeded, want error", test.body)
			}
			if !test.wantErr && err != nil {
				t.Fatalf("RejectGeminiInteractionsContinuationToken(%s): %v", test.body, err)
			}
		})
	}
}

func TestGeminiInteractionsInspectStandardRequest(t *testing.T) {
	metadata, err := InspectStandardRequest(protocol.GeminiInteractions, "gemini-2.5-flash")
	if err != nil {
		t.Fatalf("InspectStandardRequest: %v", err)
	}
	if metadata.Model == nil || *metadata.Model != "gemini-2.5-flash" {
		t.Fatalf("model = %v, want gemini-2.5-flash", metadata.Model)
	}
	if metadata.Operation != execution.OperationInteractionsCreate {
		t.Fatalf("operation = %q, want %q", metadata.Operation, execution.OperationInteractionsCreate)
	}
	if metadata.ResponsesStorePreference != execution.ResponsesStorePreferenceNone {
		t.Fatalf("store preference = %q, want %q", metadata.ResponsesStorePreference, execution.ResponsesStorePreferenceNone)
	}
}

func TestGeminiInteractionsInspectRejectsAmbiguousAndOverrideFields(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{name: "case variant model", body: `{"Model":"gemini-2.5-flash"}`},
		{name: "case variant agent", body: `{"Agent":"deep-research-1"}`},
		{name: "case variant stream", body: `{"model":"gemini-2.5-flash","Stream":true}`},
		{name: "duplicate previous interaction ID", body: `{"model":"gemini-2.5-flash","previous_interaction_id":"a","previous_interaction_id":"b"}`},
		{name: "duplicate continuation token", body: `{"model":"gemini-2.5-flash","continuation_token":"a","continuation_token":"b"}`},
		{name: "override shaped object", body: `{"model":"gemini-2.5-flash","overrides":{"model":"gemini-2.5-pro","previous_interaction_id":"interaction_123"}}`},
	}
	dialect := NewGeminiInteractions()
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if _, err := dialect.InspectRequest(&ParsedRequest{
				Method: http.MethodPost,
				Path:   geminiInteractionsPath,
				Body:   []byte(test.body),
			}); err == nil {
				t.Fatalf("InspectRequest(%s) succeeded, want error", test.body)
			}
		})
	}
}

func stringPointer(value string) *string { return &value }

func stringPointerEqual(left, right *string) bool {
	if left == nil || right == nil {
		return left == nil && right == nil
	}
	return *left == *right
}
