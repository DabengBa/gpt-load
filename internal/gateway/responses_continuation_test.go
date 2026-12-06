package gateway

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"gpt-load/internal/testutil/channeltest"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/app"
	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/parameteroverride"
	"gpt-load/internal/state"
	"gpt-load/internal/state/loader"
	"gpt-load/internal/telemetry"
)

func TestResponsesContinuationPinsCredentialWithoutAffinity(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		t.Run(fmt.Sprint(enabled), func(t *testing.T) {
			forwarder := &scriptedForwarder{results: []UpstreamResult{
				storedResponse("first"), storedResponse("second"), storedResponse("third"),
			}}
			handler, engine, sink := newContinuationFixture(t, forwarder)
			// 第三次请求是本用例的对照：续接不学亲和，普通请求仍走权重随机选择。
			useAffinityRandomValues(handler, 0, 0, 1)
			group := handler.manager.Current().Groups[1]
			group.AffinityEnabled = enabled
			handler.manager.Current().Groups[1] = group
			handler.manager.Current().Settings.AffinityEnabled = enabled

			serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial","store":true}`, http.StatusOK)
			serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"continue","previous_response_id":"first"}`, http.StatusOK)
			serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"continue"}`, http.StatusOK)

			assertAffinityAttemptKeys(t, forwarder.inputs, []string{"sk-one", "sk-one", "sk-two"})
			events := sink.snapshot()
			assertAffinityHits(t, events, []bool{false, false, false})
			assertAffinityContinuityHits(t, events, []bool{false, true, false})
		})
	}
}

func TestResponsesContinuationUsesNativeStorageCapabilities(t *testing.T) {
	for _, channelID := range []channel.ID{
		channel.OpenAI, channel.GPTLoad, channel.XAI, channel.NewAPI, channel.CLIProxyAPI, channel.Sub2API,
	} {
		t.Run(string(channelID), func(t *testing.T) {
			type observedRequest struct {
				PreviousResponseID string `json:"previous_response_id"`
				Store              *bool  `json:"store"`
				authorization      string
			}
			requests := make(chan observedRequest, 8)
			var count atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
				var observed observedRequest
				if err := json.NewDecoder(request.Body).Decode(&observed); err != nil {
					t.Error(err)
					writer.WriteHeader(http.StatusBadRequest)
					return
				}
				observed.authorization = request.Header.Get("Authorization")
				requests <- observed
				writer.Header().Set("Content-Type", "application/json")
				_, _ = writer.Write(storedResponse(fmt.Sprintf("response-%d", count.Add(1))).Body)
			}))
			defer server.Close()
			handler, engine, sink := newContinuationFixture(t, newTestExecutionForwarder(t))
			useAffinityRandomValues(handler, 0, 0, 0)
			setContinuationChannel(t, handler, channelID, server.URL)
			serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
			serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"response-1","input":"continue"}`, http.StatusOK)
			serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"response-2","input":"continue","store":false}`, http.StatusOK)
			if count.Load() != 3 {
				t.Fatalf("upstream attempts = %d, want 3", count.Load())
			}
			for index, id := range []string{"", "response-1", "response-2"} {
				observed := <-requests
				if observed.PreviousResponseID != id || observed.authorization != "Bearer sk-one" ||
					(index == 2 && (observed.Store == nil || *observed.Store)) {
					t.Fatalf("request %d lost continuation semantics: %+v", index, observed)
				}
			}
			assertAffinityHits(t, sink.snapshot(), []bool{false, false, false})
			assertAffinityContinuityHits(t, sink.snapshot(), []bool{false, true, true})
			if _, ok := handler.responseBindings.Lookup(1, "response-3"); ok {
				t.Fatal("store:false registered a new continuation ID")
			}
		})
	}
}

func TestResponsesContinuationRejectsUnknownAndOtherAccessKeyIDs(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{storedResponse("first")}}
	handler, engine, sink := newContinuationFixture(t, forwarder)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
	other := handler.manager.Current().AccessKeysByHash[handler.encryption.Hash("gl-client")]
	other.ID = 2
	handler.manager.Current().AccessKeysByHash[handler.encryption.Hash("gl-other")] = other
	handler.manager.Current().AccessKeysByID[other.ID] = other
	for _, request := range []struct{ key, id string }{{"gl-other", "first"}, {"gl-client", "unknown"}} {
		serveContinuation(t, engine, request.key, fmt.Sprintf(`{"model":"gpt-4o","input":"continue","previous_response_id":%q}`, request.id), http.StatusBadRequest)
	}
	if len(forwarder.inputs) != 1 {
		t.Fatalf("upstream attempts = %d, want only the initial request", len(forwarder.inputs))
	}
	assertAffinityHits(t, sink.snapshot(), []bool{false, false, false})
	assertAffinityContinuityHits(t, sink.snapshot(), []bool{false, false, false})
}

func TestResponsesContinuationUsesCurrentCandidateIntersection(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{storedResponse("first")}}
	handler, engine, sink := newContinuationFixture(t, forwarder)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
	registry := handler.registry.(*state.CredentialRegistry)
	if !registry.SetBlacklisted(1) {
		t.Fatal("blacklisting the bound credential failed")
	}
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"continue","previous_response_id":"first"}`, http.StatusServiceUnavailable)
	if len(forwarder.inputs) != 1 {
		t.Fatal("continuation escaped to the other credential")
	}
	assertAffinityHits(t, sink.snapshot(), []bool{false, false})
	assertAffinityContinuityHits(t, sink.snapshot(), []bool{false, false})
}

func TestResponsesContinuationRegistersSSEBeforeDelivery(t *testing.T) {
	var engine *gin.Engine
	writer := httptest.NewRecorder()
	var credentials []uint
	created := "event: response.created\r\n" + `data: {"type":"response.created","response":{"id":"first","object":"response","store":true}}` + "\r\n\r\n"
	completed := "event: response.completed\r\n" + `data: {"type":"response.completed","response":{"id":"first","object":"response","store":true}}` + "\r\n\r\n"
	var streamErr error
	executor := fakeExecutionExecutor{
		unary: func(_ context.Context, spec execution.AttemptSpec) execution.AttemptResult {
			credentials = append(credentials, spec.Credential.ID)
			return execution.AttemptResult{
				StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true,
				Header: http.Header{"Content-Type": {"application/json"}}, Body: storedResponse("second").Body,
			}
		},
		stream: func(_ context.Context, spec execution.AttemptSpec, sink execution.StreamSink) execution.StreamResult {
			credentials = append(credentials, spec.Credential.ID)
			for _, event := range []execution.StreamEvent{
				{Sequence: 1, Kind: execution.StreamEventReady, StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}}},
				{Sequence: 2, Kind: execution.StreamEventData, Data: []byte(created)},
				{Sequence: 3, Kind: execution.StreamEventData, Data: []byte(completed)},
			} {
				if err := sink(event); err != nil {
					// The executor callback must never block on a test
					// channel: ServeHTTP joins this goroutine, so the outer
					// test goroutine records/asserts the error after return.
					streamErr = err
					return execution.StreamResult{StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true}
				}
			}
			return execution.StreamResult{StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true}
		},
	}
	handler, runtime, _ := newContinuationFixture(t, NewExecutionForwarder(executor))
	engine = runtime
	useAffinityRandomValues(handler, 0, 0, 0)
	setContinuationChannel(t, handler, channel.NewAPI, "https://upstream.example")
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewBufferString(`{"model":"gpt-4o","input":"initial","stream":true}`))
	request.Header.Set("Authorization", "Bearer gl-client")
	// ServeHTTP returns only after the buffered forwarder has joined the
	// executor goroutine, so no extra completion channel is needed here. The
	// success path is the full created + completed payload with the response ID
	// registered for a continuation.
	engine.ServeHTTP(writer, request)
	if streamErr != nil {
		t.Fatalf("stream executor error: %v", streamErr)
	}
	want := bufferedStreamHeartbeat + created + completed
	if writer.Body.String() != want || fmt.Sprint(credentials) != "[1]" {
		t.Fatalf("SSE response = %q, credentials = %v", writer.Body.String(), credentials)
	}
	// After buffered release the response ID is registered and a continuation
	// can be made on the same credential.
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"first","input":"continue"}`, http.StatusOK)
	if fmt.Sprint(credentials) != "[1 1]" {
		t.Fatalf("after continuation credentials = %v, want second call on same credential", credentials)
	}
}

// TestResponsesContinuationRecordsSinkErrorWithoutHang proves the buffered
// continuation request cannot deadlock when the executor's sink rejects an
// event. The executor records the sink error without any blocking channel send,
// and the request must return in finite time. ServeHTTP joins the executor
// goroutine, so the outer test goroutine asserts the recorded error afterwards.
func TestResponsesContinuationRecordsSinkErrorWithoutHang(t *testing.T) {
	writer := httptest.NewRecorder()
	var credentials []uint
	var sinkMu sync.Mutex
	var sinkErr error
	created := "event: response.created\r\n" + `data: {"type":"response.created","response":{"id":"first","object":"response","store":true}}` + "\r\n\r\n"
	executor := fakeExecutionExecutor{
		unary: func(_ context.Context, spec execution.AttemptSpec) execution.AttemptResult {
			credentials = append(credentials, spec.Credential.ID)
			return execution.AttemptResult{
				StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true,
				Header: http.Header{"Content-Type": {"application/json"}}, Body: storedResponse("second").Body,
			}
		},
		stream: func(_ context.Context, spec execution.AttemptSpec, sink execution.StreamSink) execution.StreamResult {
			credentials = append(credentials, spec.Credential.ID)
			// Data before response metadata is a protocol violation: sink must
			// reject it. Recording the error must not block, otherwise the
			// executor goroutine joined by ServeHTTP would deadlock.
			if err := sink(execution.StreamEvent{Sequence: 1, Kind: execution.StreamEventData, Data: []byte(created)}); err != nil {
				sinkMu.Lock()
				sinkErr = err
				sinkMu.Unlock()
			}
			return execution.StreamResult{StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true}
		},
	}
	handler, engine, _ := newContinuationFixture(t, NewExecutionForwarder(executor))
	useAffinityRandomValues(handler, 0, 0, 0)
	setContinuationChannel(t, handler, channel.NewAPI, "https://upstream.example")
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewBufferString(`{"model":"gpt-4o","input":"initial","stream":true}`))
	request.Header.Set("Authorization", "Bearer gl-client")
	done := make(chan struct{})
	go func() {
		engine.ServeHTTP(writer, request)
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("buffered continuation sink-error path did not return in finite time")
	}
	sinkMu.Lock()
	recorded := sinkErr
	sinkMu.Unlock()
	if recorded == nil {
		t.Fatal("the sink rejection was not recorded by the executor")
	}
	if !errors.Is(recorded, ErrUpstreamProtocol) {
		t.Fatalf("sink error = %v, want ErrUpstreamProtocol", recorded)
	}
	if len(credentials) == 0 {
		t.Fatal("the executor never observed a credential")
	}
}

func TestResponsesContinuationKeepsBindingAcrossEntryCooldownAndConfigPublication(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{storedResponse("first"), storedResponse("second")}}
	handler, engine, sink := newContinuationFixture(t, forwarder)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
	handler.manager.Current().Groups[1].Models[0].EntryID = "e000000000001"
	registry := handler.registry.(*state.CredentialRegistry)
	if ok, _ := registry.SetEntryCooldownForEntry(1, "e000000000001", time.Now().Add(time.Hour)); !ok {
		t.Fatal("set entry cooldown failed")
	}
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"first","input":"continue"}`, http.StatusServiceUnavailable)
	if len(forwarder.inputs) != 1 {
		t.Fatal("cooldown did not reuse existing candidate rejection")
	}
	if ok := registry.RecoverEntryForEntry(1, "e000000000001"); !ok {
		t.Fatal("recovering the entry failed")
	}
	handler.manager.Current().Revision++
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"first","input":"continue"}`, http.StatusOK)
	assertAffinityAttemptKeys(t, forwarder.inputs, []string{"sk-one", "sk-one"})
	events := sink.snapshot()
	assertAffinityHits(t, events, []bool{false, false, false})
	assertAffinityContinuityHits(t, events, []bool{false, false, true})
}

func TestResponsesContinuationFailureExhaustsBoundCandidate(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{
		storedResponse("first"),
		{StatusCode: http.StatusServiceUnavailable, Body: []byte(`{"error":{"message":"upstream unavailable"}}`)},
		storedResponse("must-not-retry"),
	}}
	handler, engine, sink := newContinuationFixture(t, forwarder)
	handler.manager.Current().Settings.RetryCount = 3
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
	response := serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"first","input":"continue"}`, http.StatusServiceUnavailable)
	if response.Body.String() != string(forwarder.results[1].Body) {
		t.Fatal("the original upstream error was replaced")
	}
	assertAffinityAttemptKeys(t, forwarder.inputs, []string{"sk-one", "sk-one"})
	events := sink.snapshot()
	if len(events[1].Attempts) != 1 || events[1].Attempts[0].WillRetry || events[1].AffinityHit || !events[1].ContinuityHit {
		t.Fatalf("failure telemetry = %#v", events[1])
	}
}

func TestResponsesContinuationRejectsChangedCredentialIdentity(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{storedResponse("first")}}
	handler, engine, _ := newContinuationFixture(t, forwarder)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
	ref, _ := handler.registry.CredentialRef(1)
	registry := handler.registry.(*state.CredentialRegistry)
	if err := registry.ApplyCredentialImport(1, []state.CredentialEntry{{
		ID: 1, GroupID: 1, Version: ref.Version + 1,
		IdentityGeneration: ref.IdentityGeneration + 10, Fingerprint: ref.Fingerprint, EncryptedValue: ref.EncryptedValue,
	}}); err != nil {
		t.Fatal(err)
	}
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"first","input":"continue"}`, http.StatusServiceUnavailable)
	if len(forwarder.inputs) != 1 {
		t.Fatal("old ID inherited a replacement identity")
	}
}

func TestResponsesContinuationDoesNotLearnUnstoredOrUnrelatedResponses(t *testing.T) {
	for _, test := range []struct{ request, response string }{
		{`{"model":"gpt-4o","input":"initial","store":false}`, string(storedResponse("first").Body)},
		{`{"model":"gpt-4o","input":"initial"}`, `{"id":"first","object":"response","store":false}`},
		{`{"model":"gpt-4o","input":"initial"}`, `{"id":"first","object":"chat.completion"}`},
	} {
		forwarder := &scriptedForwarder{results: []UpstreamResult{{StatusCode: http.StatusOK, Body: []byte(test.response)}}}
		_, engine, _ := newContinuationFixture(t, forwarder)
		serveContinuation(t, engine, "gl-client", test.request, http.StatusOK)
		serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"first","input":"continue"}`, http.StatusBadRequest)
		if len(forwarder.inputs) != 1 {
			t.Fatal("unavailable response ID reached an upstream")
		}
	}
}

func TestResponsesContinuationRejectsConflictingResponseBeforeDelivery(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{
		storedResponse("shared-id"), storedResponse("shared-id"), storedResponse("continued"),
	}}
	handler, engine, _ := newContinuationFixture(t, forwarder)
	// 第二次请求必须落在另一个凭据上，才能在同一个 access key 内制造归属冲突。
	useAffinityRandomValues(handler, 0, 1, 0)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"first"}`, http.StatusOK)
	response := serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"independent"}`, http.StatusBadGateway)
	if bytes.Contains(response.Body.Bytes(), []byte("shared-id")) {
		t.Fatal("conflicting response ID was exposed")
	}
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"shared-id","input":"continue"}`, http.StatusOK)
	assertAffinityAttemptKeys(t, forwarder.inputs, []string{"sk-one", "sk-two", "sk-one"})
}

func TestResponsesContinuationRejectsLegacyOverrideBeforeForward(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{storedResponse("first")}}
	handler, engine, _ := newContinuationFixture(t, forwarder)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
	rules, err := parameteroverride.Compile([]any{map[string]any{"set": map[string]any{"previous_response_id": "wrong"}}})
	if err != nil {
		t.Fatal(err)
	}
	group := handler.manager.Current().Groups[1]
	group.ParameterOverrides = rules
	handler.manager.Current().Groups[1] = group
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"first","input":"continue"}`, http.StatusServiceUnavailable)
	if len(forwarder.inputs) != 1 {
		t.Fatal("legacy override dispatched a changed continuation")
	}
}

func TestResponsesContinuationResumesLegacyCredentialIdentityCheckpoint(t *testing.T) {
	for _, changed := range []bool{false, true} {
		t.Run(fmt.Sprintf("credential_changed=%t", changed), func(t *testing.T) {
			before, engine, _ := newContinuationFixture(t, &scriptedForwarder{results: []UpstreamResult{storedResponse("legacy-response")}})
			params := json.RawMessage(`{"base_url":"https://upstream.example"}`)
			const fingerprint = "checkpoint-identity"
			// Pre-PR204 FNV-1a digest of fingerprint, NUL, openai, NUL,
			// api_key, NUL, params. Do not derive this fixture with the current loader.
			const legacyGeneration uint64 = 7563311325893489693
			setIdentity := func(handler *Handler, generation uint64) {
				t.Helper()
				ref, _ := handler.registry.CredentialRef(1)
				if err := handler.registry.(*state.CredentialRegistry).ApplyCredentialImport(1, []state.CredentialEntry{{
					ID: 1, GroupID: 1, Version: ref.Version, IdentityGeneration: generation,
					Fingerprint: ref.Fingerprint, EncryptedValue: ref.EncryptedValue,
				}}); err != nil {
					t.Fatal(err)
				}
			}
			setIdentity(before, legacyGeneration)
			useAffinityRandomValues(before, 0)
			serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
			dir := t.TempDir()
			if err := app.NewFileRuntimeStateCheckpoint(dir, nil, nil, before.responseBindings).Save(t.Context()); err != nil {
				t.Fatal(err)
			}
			forwarder := &scriptedForwarder{results: []UpstreamResult{storedResponse("continued")}}
			after, restarted, _ := newContinuationFixture(t, forwarder)
			currentFingerprint := fingerprint
			if changed {
				currentFingerprint += "-replacement"
			}
			setIdentity(after, loader.CredentialIdentityGeneration(currentFingerprint, "openai", params))
			if err := app.NewFileRuntimeStateCheckpoint(dir, nil, nil, after.responseBindings).Restore(t.Context()); err != nil {
				t.Fatal(err)
			}
			status, attempts := http.StatusOK, 1
			if changed {
				status, attempts = http.StatusServiceUnavailable, 0
			}
			serveContinuation(t, restarted, "gl-client", `{"model":"gpt-4o","previous_response_id":"legacy-response","input":"continue"}`, status)
			if len(forwarder.inputs) != attempts {
				t.Fatalf("upstream attempts = %d, want %d", len(forwarder.inputs), attempts)
			}
			if !changed {
				assertAffinityAttemptKeys(t, forwarder.inputs, []string{"sk-one"})
			}
		})
	}
}

func TestResponsesContinuationResumesFromRuntimeCheckpoint(t *testing.T) {
	before, engine, _ := newContinuationFixture(t, &scriptedForwarder{results: []UpstreamResult{storedResponse("before-restart")}})
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
	dir := t.TempDir()
	checkpoint := app.NewFileRuntimeStateCheckpoint(dir, nil, nil, before.responseBindings)
	if err := checkpoint.Save(context.Background()); err != nil {
		t.Fatal(err)
	}
	forwarder := &scriptedForwarder{results: []UpstreamResult{storedResponse("new-root"), storedResponse("continued")}}
	after, restarted, _ := newContinuationFixture(t, forwarder)
	if err := app.NewFileRuntimeStateCheckpoint(dir, nil, nil, after.responseBindings).Restore(context.Background()); err != nil {
		t.Fatal(err)
	}
	serveContinuation(t, restarted, "gl-client", `{"model":"gpt-4o","input":"another root"}`, http.StatusOK)
	serveContinuation(t, restarted, "gl-client", `{"model":"gpt-4o","previous_response_id":"before-restart","input":"continue"}`, http.StatusOK)
	assertAffinityAttemptKeys(t, forwarder.inputs, []string{"sk-one", "sk-one"})
}

func TestResponsesContinuationLearnsCompressedJSONResponse(t *testing.T) {
	var compressed bytes.Buffer
	zipper := gzip.NewWriter(&compressed)
	if _, err := zipper.Write(storedResponse("compressed-response").Body); err != nil {
		t.Fatal(err)
	}
	if err := zipper.Close(); err != nil {
		t.Fatal(err)
	}
	var credentials []uint
	executor := fakeExecutionExecutor{unary: func(_ context.Context, spec execution.AttemptSpec) execution.AttemptResult {
		credentials = append(credentials, spec.Credential.ID)
		return execution.AttemptResult{
			StatusCode: http.StatusOK, DispatchState: execution.DispatchMaybeSent, ResponseStarted: true,
			Header: http.Header{"Content-Type": {"application/json"}, "Content-Encoding": {"gzip"}},
			Body:   compressed.Bytes(),
		}
	}}
	_, engine, _ := newContinuationFixture(t, NewExecutionForwarder(executor))
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"initial"}`, http.StatusOK)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","previous_response_id":"compressed-response","input":"continue"}`, http.StatusOK)
	if fmt.Sprint(credentials) != "[1 1]" {
		t.Fatalf("compressed response resumed through credentials %v", credentials)
	}
}

func TestResponsesPromptCacheKeyAffinitySeparatesSignalsAndContinuity(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{
		storedResponse("one"), storedResponse("two"), storedResponse("three"), storedResponse("four"),
	}}
	handler, engine, sink := newContinuationFixture(t, forwarder)
	// 每个请求都会创建一次调度迭代器，因此随机值按请求顺序消耗；
	// 第三次请求（cache-b）需要落到第二个凭据上。
	useAffinityRandomValues(handler, 0, 0, 1, 0)

	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","prompt_cache_key":"cache-a"}`, http.StatusOK)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","prompt_cache_key":"cache-a"}`, http.StatusOK)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","prompt_cache_key":"cache-b"}`, http.StatusOK)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","prompt_cache_key":"cache-b"}`, http.StatusOK)

	assertAffinityAttemptKeys(t, forwarder.inputs, []string{"sk-one", "sk-one", "sk-two", "sk-two"})
	events := sink.snapshot()
	assertAffinityHits(t, events, []bool{false, true, false, true})
	assertAffinityContinuityHits(t, events, []bool{false, false, false, false})
	assertAffinitySources(t, events, []telemetry.AffinitySource{
		telemetry.AffinitySourcePromptCacheKey, telemetry.AffinitySourcePromptCacheKey,
		telemetry.AffinitySourcePromptCacheKey, telemetry.AffinitySourcePromptCacheKey,
	})
	assertAffinityStates(t, events, []telemetry.AffinityState{
		telemetry.AffinityStateCacheMiss, telemetry.AffinityStateHit,
		telemetry.AffinityStateCacheMiss, telemetry.AffinityStateHit,
	})
}

func TestResponsesPromptCacheKeyIsolatesFromPrefixFallback(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{
		storedResponse("one"), storedResponse("two"), storedResponse("three"),
	}}
	handler, engine, sink := newContinuationFixture(t, forwarder)
	useAffinityRandomValues(handler, 0, 1)

	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","prompt_cache_key":"explicit-key","input":"stable-turn"}`, http.StatusOK)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"stable-turn"}`, http.StatusOK)
	serveContinuation(t, engine, "gl-client", `{"model":"gpt-4o","input":"stable-turn"}`, http.StatusOK)

	assertAffinityAttemptKeys(t, forwarder.inputs, []string{"sk-one", "sk-two", "sk-two"})
	events := sink.snapshot()
	assertAffinityHits(t, events, []bool{false, false, true})
	assertAffinitySources(t, events, []telemetry.AffinitySource{
		telemetry.AffinitySourcePromptCacheKey,
		telemetry.AffinitySourcePromptPrefix,
		telemetry.AffinitySourcePromptPrefix,
	})
	assertAffinityStates(t, events, []telemetry.AffinityState{
		telemetry.AffinityStateCacheMiss,
		telemetry.AffinityStateCacheMiss,
		telemetry.AffinityStateHit,
	})
}

func TestResponsesPromptCacheKeyFailureDoesNotLearn(t *testing.T) {
	forwarder := &scriptedForwarder{streamResults: []UpstreamResult{
		{StatusCode: http.StatusOK, Committed: true, Stream: StreamObservation{EndReason: StreamEndProviderIncomplete}},
		{StatusCode: http.StatusOK, Committed: true, Stream: StreamObservation{EndReason: StreamEndCleanEOF}},
		{StatusCode: http.StatusOK, Committed: true, Stream: StreamObservation{EndReason: StreamEndCleanEOF}},
	}}
	handler, engine, sink := newContinuationFixture(t, forwarder)
	useAffinityRandomValues(handler, 0, 1)
	body := `{"model":"gpt-4o","stream":true,"input":"stable-turn","prompt_cache_key":"failure-key"}`

	serveContinuation(t, engine, "gl-client", body, http.StatusOK)
	serveContinuation(t, engine, "gl-client", body, http.StatusOK)
	serveContinuation(t, engine, "gl-client", body, http.StatusOK)

	assertAffinityAttemptKeys(t, forwarder.streamInputs, []string{"sk-one", "sk-two", "sk-two"})
	events := sink.snapshot()
	assertAffinityHits(t, events, []bool{false, false, true})
	assertAffinityStates(t, events, []telemetry.AffinityState{
		telemetry.AffinityStateCacheMiss,
		telemetry.AffinityStateCacheMiss,
		telemetry.AffinityStateHit,
	})
}

func storedResponse(id string) UpstreamResult {
	return UpstreamResult{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body:       []byte(fmt.Sprintf(`{"id":%q,"object":"response","status":"completed","store":true,"output":[]}`, id)),
	}
}

func newContinuationFixture(t *testing.T, forwarder AttemptForwarder) (*Handler, *gin.Engine, *recordingRequestLogSink) {
	t.Helper()
	handler, _, _ := newHandlerForTest(t, forwarder, "sk-one", "sk-two")
	handler.dialects = dialect.NewSet(dialect.NewOpenAIResponses())
	sink := &recordingRequestLogSink{}
	handler.requestLogSink = sink
	engine := gin.New()
	bindGatewayRoutesForTest(t, engine, handler)
	return handler, engine, sink
}

// setContinuationChannel republishes the two-credential fixture onto one channel
// and base URL. Each credential keeps its own group: dev 合同要求每个分组只有一个上游凭据。
func setContinuationChannel(t *testing.T, handler *Handler, channelID channel.ID, baseURL string) {
	t.Helper()
	params, err := json.Marshal(map[string]string{"base_url": baseURL})
	if err != nil {
		t.Fatal(err)
	}
	groups := make([]state.GroupConfig, 0, 2)
	credentials := make([]state.CredentialConfig, 0, 2)
	for _, id := range []uint{1, 2} {
		groups = append(groups, state.GroupConfig{
			ID: id, Name: string(channelID), ChannelID: channelID,
			Params: params, Models: []state.ModelConfig{{ID: "gpt-4o", EntryID: "e000000000001"}}, Enabled: true,
		})
		credentials = append(credentials, state.CredentialConfig{
			ID: id, GroupID: id, Version: 1, IdentityGeneration: uint64(id),
			Fingerprint: fmt.Sprintf("credential-%d", id),
		})
	}
	if _, err := handler.manager.Publish(state.CompileInput{
		ChannelRegistry: channeltest.NewRegistry(t),
		Groups:          groups,
		Credentials:     credentials,
		AccessKeys: []state.AccessKeyConfig{{
			ID: 1, Name: "client", KeyHash: handler.encryption.Hash("gl-client"), Status: state.AccessKeyStatusActive,
		}},
	}); err != nil {
		t.Fatal(err)
	}
}

func serveContinuation(t *testing.T, engine http.Handler, key, body string, status int) *httptest.ResponseRecorder {
	t.Helper()
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewBufferString(body))
	request.Header.Set("Authorization", "Bearer "+key)
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	engine.ServeHTTP(response, request)
	if response.Code != status {
		t.Fatalf("status = %d, want %d; body = %s", response.Code, status, response.Body.String())
	}
	return response
}
