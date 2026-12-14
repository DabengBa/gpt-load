package gateway

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/app"
	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
	"gpt-load/internal/testutil/channeltest"
)

func newInteractionFixtureWithModels(t *testing.T, forwarder AttemptForwarder, allowedModels map[string]struct{}) (*Handler, *gin.Engine) {
	t.Helper()
	handler, _, _ := newHandlerForTest(t, forwarder, "sk-one", "sk-two")
	handler.dialects = dialect.NewSet(dialect.NewGeminiInteractions(), dialect.NewOpenAIResponses())
	engine := gin.New()
	bindGatewayRoutesForTest(t, engine, handler)
	params := []byte(`{"base_url":"https://upstream.example"}`)
	groups := []state.GroupConfig{
		{ID: 1, Name: "gemini", ChannelID: channel.GeminiInteractions, Params: params, Models: []state.ModelConfig{{ID: "gemini-2.5", Alias: "public-model", EntryID: "e000000000001"}}, Enabled: true},
		{ID: 2, Name: "gemini-2", ChannelID: channel.GeminiInteractions, Params: params, Models: []state.ModelConfig{{ID: "gemini-2.5", Alias: "other-model", EntryID: "e000000000002"}}, Enabled: true},
	}
	credentials := make([]state.CredentialConfig, 0, 2)
	for _, id := range []uint{1, 2} {
		credentials = append(credentials, state.CredentialConfig{
			ID: id, GroupID: id, Version: 1, IdentityGeneration: uint64(id),
			Fingerprint: fmt.Sprintf("credential-%d", id),
		})
	}
	access := state.AccessKeyConfig{
		ID: 1, Name: "client", KeyHash: handler.encryption.Hash("gl-client"),
		Status: state.AccessKeyStatusActive,
		Filters: state.FilterSet{
			Protocols: map[protocol.Protocol]struct{}{protocol.GeminiInteractions: {}, protocol.OpenAIResponses: {}},
			Models:    allowedModels,
		},
	}

	if _, err := handler.manager.Publish(state.CompileInput{
		ChannelRegistry: channeltest.NewRegistry(t), Groups: groups, Credentials: credentials,
		AccessKeys: []state.AccessKeyConfig{access},
	}); err != nil {
		t.Fatal(err)
	}
	return handler, engine
}

func newInteractionFixture(t *testing.T, forwarder AttemptForwarder) (*Handler, *gin.Engine) {
	return newInteractionFixtureWithModels(t, forwarder, nil)
}

func interactionResult(id string) UpstreamResult {
	return UpstreamResult{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body:       []byte(fmt.Sprintf(`{"id":%q,"object":"interaction","status":"completed","model":"gemini-2.5","outputs":[]}`, id)),
	}
}

type recordingInteractionBindings struct {
	*state.GeminiInteractionBindings
	recorded chan struct{}
	once     *sync.Once
}

func (bindings *recordingInteractionBindings) RecordWithContext(
	accessKeyID uint,
	responseID string,
	ref state.CredentialRef,
	clientProtocol protocol.Protocol,
	model string,
) bool {
	// Signal only after RecordWithRoute has written the exact entry/alias, so a
	// GET released by the recorded signal cannot observe a half-written binding.
	return bindings.GeminiInteractionBindings.RecordWithContext(accessKeyID, responseID, ref, clientProtocol, model)
}

func (bindings *recordingInteractionBindings) RecordWithRoute(
	accessKeyID uint,
	responseID string,
	ref state.CredentialRef,
	model, entryID, upstreamModelID string,
) bool {
	ok := bindings.GeminiInteractionBindings.RecordWithRoute(
		accessKeyID, responseID, ref, model, entryID, upstreamModelID,
	)
	if ok {
		bindings.once.Do(func() { close(bindings.recorded) })
	}
	return ok
}

func (bindings *recordingInteractionBindings) Invalidate(accessKeyID uint, responseID string) {
	bindings.GeminiInteractionBindings.Invalidate(accessKeyID, responseID)
}

func serveInteraction(t *testing.T, engine http.Handler, key, method, path, body string, status int) *httptest.ResponseRecorder {
	t.Helper()
	request := httptest.NewRequest(method, path, strings.NewReader(body))
	request.Header.Set("Authorization", "Bearer "+key)
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	engine.ServeHTTP(response, request)
	if response.Code != status {
		t.Fatalf("%s %s status = %d, want %d; body = %s", method, path, response.Code, status, response.Body.String())
	}
	return response
}

func TestGeminiInteractionsConvertedResponsesOwnership(t *testing.T) {
	stored := UpstreamResult{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"application/json"}}, Body: []byte(`{"id":"i-1","object":"response","store":true}`)}
	deleted := UpstreamResult{StatusCode: http.StatusOK, Header: stored.Header, Body: []byte(`{"id":"i-1","object":"response","deleted":true}`)}
	forwarder := &scriptedForwarder{results: []UpstreamResult{stored, stored, stored, deleted}}
	handler, engine := newInteractionFixtureWithModels(t, forwarder, map[string]struct{}{"public-model": {}})
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1/responses", `{"model":"public-model","input":"hello","store":true}`, http.StatusOK)
	checkpoint := handler.responseBindings.CaptureCheckpoint()
	if len(checkpoint) != 1 || checkpoint[0].Protocol != string(protocol.OpenAIResponses) || checkpoint[0].EntryID != "e000000000001" {
		t.Fatalf("unexpected converted ownership checkpoint: %+v", checkpoint)
	}
	handler.responseBindings.Invalidate(1, "i-1")
	if err := handler.responseBindings.RestoreCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}
	serveInteraction(t, engine, "gl-client", http.MethodGet, "/v1beta/interactions/i-1", "", http.StatusNotFound)
	serveInteraction(t, engine, "gl-client", http.MethodGet, "/v1/responses/i-1", "", http.StatusOK)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1/responses", `{"model":"public-model","previous_response_id":"i-1","input":"more"}`, http.StatusOK)
	serveInteraction(t, engine, "gl-client", http.MethodDelete, "/v1/responses/i-1", "", http.StatusOK)
	serveInteraction(t, engine, "gl-client", http.MethodGet, "/v1/responses/i-1", "", http.StatusNotFound)
	if len(forwarder.inputs) != 4 {
		t.Fatalf("upstream attempts = %d, want 4", len(forwarder.inputs))
	}
	for _, input := range forwarder.inputs {
		if input.Credential.ID != 1 || input.RouteMode != execution.RouteConverted {
			t.Fatalf("converted input lost original owner: %+v", input)
		}
	}
}

func TestGeminiInteractionsOwnershipRejectsWrongAccessKey(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{interactionResult("i-1")}}
	handler, engine := newInteractionFixture(t, forwarder)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","input":"hello"}`, http.StatusOK)
	other := handler.manager.Current().AccessKeysByHash[handler.encryption.Hash("gl-client")]
	other.ID = 2
	handler.manager.Current().AccessKeysByHash[handler.encryption.Hash("gl-other")] = other
	handler.manager.Current().AccessKeysByID[other.ID] = other
	serveInteraction(t, engine, "gl-other", http.MethodGet, "/v1beta/interactions/i-1", "", http.StatusNotFound)
	serveInteraction(t, engine, "gl-other", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","previous_interaction_id":"i-1","input":"continue"}`, http.StatusBadRequest)
	if len(forwarder.inputs) != 1 {
		t.Fatalf("upstream attempts = %d, want only create", len(forwarder.inputs))
	}
}

func TestGeminiInteractionsResourceRequiresOriginalRoute(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{interactionResult("i-1"), interactionResult("i-1")}}
	handler, engine := newInteractionFixtureWithModels(t, forwarder, map[string]struct{}{"public-model": {}, "other-alias": {}})
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions", `{"model":"public-model","input":"hello"}`, http.StatusOK)
	serveInteraction(t, engine, "gl-client", http.MethodGet, "/v1beta/interactions/i-1", "", http.StatusOK)
	access := handler.manager.Current().AccessKeysByID[1]
	_, err := handler.manager.Publish(state.CompileInput{
		ChannelRegistry: channeltest.NewRegistry(t),
		Groups: []state.GroupConfig{{ID: 1, Name: "gemini", ChannelID: channel.GeminiInteractions, Enabled: true,
			Params: []byte(`{"base_url":"https://upstream.example"}`), Models: []state.ModelConfig{{ID: "gemini-2.5", Alias: "other-alias", EntryID: "e000000000002"}}}},
		Credentials: []state.CredentialConfig{{ID: 1, GroupID: 1, Version: 1, IdentityGeneration: 1, Fingerprint: "credential-1"}},
		AccessKeys:  []state.AccessKeyConfig{{ID: access.ID, Name: "client", KeyHash: handler.encryption.Hash("gl-client"), Status: access.Status, Filters: access.Filters}},
	})
	if err != nil {
		t.Fatal(err)
	}
	serveInteraction(t, engine, "gl-client", http.MethodGet, "/v1beta/interactions/i-1", "", http.StatusNotFound)
	if len(forwarder.inputs) != 2 {
		t.Fatalf("upstream attempts = %d, want create and first GET", len(forwarder.inputs))
	}
}

func TestGeminiInteractionsOwnershipPreservesAliasPermission(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{interactionResult("i-1")}}
	handler, engine := newInteractionFixture(t, forwarder)
	// Bind the interaction under the model this access key is allowed to use.
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","input":"hello"}`, http.StatusOK)
	// A different access key whose model filter excludes the original alias must
	// not be able to retrieve or continue the interaction.
	access := handler.manager.Current().AccessKeysByHash[handler.encryption.Hash("gl-client")]
	access.ID = 2
	access.Filters = state.FilterSet{
		Protocols: map[protocol.Protocol]struct{}{protocol.GeminiInteractions: {}},
		Models:    map[string]struct{}{"other-model": {}},
	}
	handler.manager.Current().AccessKeysByHash[handler.encryption.Hash("gl-other")] = access
	handler.manager.Current().AccessKeysByID[access.ID] = access
	serveInteraction(t, engine, "gl-other", http.MethodGet, "/v1beta/interactions/i-1", "", http.StatusNotFound)
	serveInteraction(t, engine, "gl-other", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","previous_interaction_id":"i-1","input":"continue"}`, http.StatusBadRequest)
	if len(forwarder.inputs) != 1 {
		t.Fatalf("upstream attempts = %d, want only the permitted create", len(forwarder.inputs))
	}
}

func TestGeminiInteractionsRegistersSSEBeforeDelivery(t *testing.T) {
	var credentials []uint
	created := "event: interaction.created\r\n" + `data: {"event_type":"interaction.created","interaction":{"id":"i-1","store":true}}` + "\r\n\r\n"
	completed := "event: interaction.completed\r\n" + `data: {"event_type":"interaction.completed","interaction":{"id":"i-1","store":true}}` + "\r\n\r\n"
	executor := fakeExecutionExecutor{
		stream: func(_ context.Context, spec execution.AttemptSpec, sink execution.StreamSink) execution.StreamResult {
			credentials = append(credentials, spec.Credential.ID)
			for _, event := range []execution.StreamEvent{
				{Sequence: 1, Kind: execution.StreamEventReady, StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}}},
				{Sequence: 2, Kind: execution.StreamEventData, Data: []byte(created)},
				{Sequence: 3, Kind: execution.StreamEventData, Data: []byte(completed)},
			} {
				if err := sink(event); err != nil {
					return execution.StreamResult{StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true}
				}
			}
			return execution.StreamResult{StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true}
		},
	}
	handler, engine := newInteractionFixture(t, NewExecutionForwarder(executor))
	useAffinityRandomValues(handler, 0, 0, 0)
	request := httptest.NewRequest(http.MethodPost, "/v1beta/interactions",
		bytes.NewBufferString(`{"model":"public-model","input":"hello","stream":true}`))
	request.Header.Set("Authorization", "Bearer gl-client")
	response := httptest.NewRecorder()
	engine.ServeHTTP(response, request)
	if response.Body.String() != created+completed || fmt.Sprint(credentials) != "[1]" {
		t.Fatalf("SSE response = %q, credentials = %v", response.Body.String(), credentials)
	}
	if _, ok := handler.interactionBindings.Lookup(1, "i-1"); !ok {
		t.Fatal("interaction.created was not registered before delivery")
	}
}

type interactionResponseRecorder struct {
	*httptest.ResponseRecorder
	flushed chan struct{}
	once    sync.Once
}

func (w *interactionResponseRecorder) Flush() {
	w.ResponseRecorder.Flush()
	if w.Body.Len() > 0 {
		w.once.Do(func() { close(w.flushed) })
	}
}

func TestGeminiInteractionsLiveStreamPausesAtCreatedBeforeGet(t *testing.T) {
	created := "event: interaction.created\r\n" + `data: {"event_type":"interaction.created","interaction":{"id":"i-live","status":"in_progress","model":"public-model"}}` + "\r\n\r\n"
	completed := "event: interaction.completed\r\n" + `data: {"event_type":"interaction.completed","interaction":{"id":"i-live","status":"completed","model":"public-model"}}` + "\r\n\r\n"
	release := make(chan struct{})

	events := []execution.StreamEvent{
		{Sequence: 1, Kind: execution.StreamEventReady, StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}}},
		{Sequence: 2, Kind: execution.StreamEventData, Data: []byte(created)},
		{Sequence: 3, Kind: execution.StreamEventData, Data: []byte(completed)},
	}
	executor := fakeExecutionExecutor{
		unary: func(_ context.Context, _ execution.AttemptSpec) execution.AttemptResult {
			return execution.AttemptResult{
				DispatchState:   execution.DispatchMaybeSent,
				ResponseStarted: true,
				StatusCode:      http.StatusOK,
				Header:          http.Header{"Content-Type": {"application/json"}},
				Body:            []byte(`{"id":"i-live"}`),
			}
		},
		stream: func(_ context.Context, _ execution.AttemptSpec, sink execution.StreamSink) execution.StreamResult {
			for i, event := range events {
				if err := sink(event); err != nil {
					return execution.StreamResult{StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true}
				}
				if i == 1 {
					<-release
				}
			}
			return execution.StreamResult{StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true}
		},
	}
	handler, engine := newInteractionFixture(t, NewExecutionForwarder(executor))
	useAffinityRandomValues(handler, 0, 0, 0)
	originalBindings := handler.interactionBindings.(*state.GeminiInteractionBindings)
	handler.interactionBindings = &recordingInteractionBindings{
		GeminiInteractionBindings: originalBindings,
		recorded:                  make(chan struct{}),
		once:                      new(sync.Once),
	}
	request := httptest.NewRequest(http.MethodPost, "/v1beta/interactions",
		strings.NewReader(`{"model":"public-model","input":"hello","stream":true}`))
	request.Header.Set("Authorization", "Bearer gl-client")
	response := &interactionResponseRecorder{ResponseRecorder: httptest.NewRecorder(), flushed: make(chan struct{})}
	done := make(chan struct{})
	go func() {
		engine.ServeHTTP(response, request)
		close(done)
	}()
	select {
	case <-handler.interactionBindings.(*recordingInteractionBindings).recorded:
	case <-time.After(2 * time.Second):
		t.Fatal("interaction.created was not observed while upstream stream was paused")
	}
	select {
	case <-response.flushed:
	case <-time.After(2 * time.Second):
		t.Fatal("created event not flushed")
	}
	if response.Body.String() != created {
		t.Fatalf("body before release = %q, want created event only", response.Body.String())
	}
	get := serveInteraction(t, engine, "gl-client", http.MethodGet, "/v1beta/interactions/i-live", "", http.StatusOK)
	if !strings.Contains(get.Body.String(), `"id":"i-live"`) {
		t.Fatalf("GET before completion = %s", get.Body.String())
	}
	if got := get.Header().Get(debugHeaderGroup); got != "gemini" {
		t.Fatalf("GET group = %q, want bound group gemini", got)
	}
	close(release)
	<-done
	if response.Body.String() != created+completed {
		t.Fatalf("final body = %q, want created + completed", response.Body.String())
	}
}

func TestGeminiInteractionsPreviousCreatesAndRecordsNewID(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{
		interactionResult("i-first"),
		interactionResult("i-second"),
	}}
	handler, engine := newInteractionFixture(t, forwarder)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","input":"hello"}`, http.StatusOK)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","previous_interaction_id":"i-first","input":"continue"}`, http.StatusOK)
	if _, ok := handler.interactionBindings.Lookup(1, "i-first"); !ok {
		t.Fatal("original interaction binding missing")
	}
	if binding, ok := handler.interactionBindings.Lookup(1, "i-second"); !ok || binding.Model != "public-model" {
		t.Fatalf("new previous-ID binding = %+v, found = %v", binding, ok)
	}
	if len(forwarder.inputs) != 2 {
		t.Fatalf("upstream attempts = %d, want 2", len(forwarder.inputs))
	}
}

func TestGeminiInteractionsPreviousRejectsChangedAlias(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{interactionResult("i-first")}}
	_, engine := newInteractionFixture(t, forwarder)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","input":"hello"}`, http.StatusOK)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"other-model","previous_interaction_id":"i-first","input":"continue"}`, http.StatusBadRequest)
	if len(forwarder.inputs) != 1 {
		t.Fatalf("upstream attempts = %d, want only the original create", len(forwarder.inputs))
	}
}

func TestGeminiInteractionsBindingStoresExactRoute(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{interactionResult("i-1")}}
	handler, engine := newInteractionFixture(t, forwarder)
	useAffinityRandomValues(handler, 0, 0, 0)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","input":"hello"}`, http.StatusOK)
	binding, ok := handler.interactionBindings.Lookup(1, "i-1")
	if !ok {
		t.Fatal("interaction binding missing")
	}
	if binding.EntryID != "e000000000001" || binding.UpstreamModelID != "gemini-2.5" {
		t.Fatalf("binding route = %q/%q, want e000000000001/gemini-2.5", binding.EntryID, binding.UpstreamModelID)
	}
}

func TestGeminiInteractionsBindingsCheckpoint(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{interactionResult("i-1")}}
	handler, engine := newInteractionFixture(t, forwarder)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","input":"hello"}`, http.StatusOK)
	dataDir := t.TempDir()
	if err := app.NewGeminiInteractionRuntimeStateCheckpoint(dataDir, handler.interactionBindings.(*state.GeminiInteractionBindings)).Save(t.Context()); err != nil {
		t.Fatal(err)
	}
	reloaded, _ := newInteractionFixture(t, &scriptedForwarder{results: []UpstreamResult{interactionResult("i-2")}})
	if err := app.NewGeminiInteractionRuntimeStateCheckpoint(dataDir, reloaded.interactionBindings.(*state.GeminiInteractionBindings)).Restore(t.Context()); err != nil {
		t.Fatal(err)
	}
	if binding, ok := reloaded.interactionBindings.Lookup(1, "i-1"); !ok ||
		binding.Model != "public-model" || binding.Protocol != string(protocol.GeminiInteractions) {
		t.Fatalf("checkpoint restored binding = %+v, found = %v", binding, ok)
	}
}

func TestGeminiInteractionsDeleteInvalidatesOwnerCancelKeeps(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{interactionResult("i-1"), interactionResult("i-1"), interactionResult("i-1")}}
	handler, engine := newInteractionFixture(t, forwarder)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions",
		`{"model":"public-model","input":"hello"}`, http.StatusOK)
	serveInteraction(t, engine, "gl-client", http.MethodPost, "/v1beta/interactions/i-1/cancel", `{}`, http.StatusOK)
	if _, ok := handler.interactionBindings.Lookup(1, "i-1"); !ok {
		t.Fatal("cancel removed owner binding")
	}
	forwarder.results[2] = UpstreamResult{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body:       []byte(`{"id":"i-1","object":"interaction","deleted":true}`),
	}
	serveInteraction(t, engine, "gl-client", http.MethodDelete, "/v1beta/interactions/i-1", "", http.StatusOK)
	if _, ok := handler.interactionBindings.Lookup(1, "i-1"); ok {
		t.Fatal("DELETE did not invalidate owner binding")
	}
}
