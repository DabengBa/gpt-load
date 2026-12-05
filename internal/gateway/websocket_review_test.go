package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/parameteroverride"
	"gpt-load/internal/protocol"
	"gpt-load/internal/ratelimit"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
	"gpt-load/internal/telemetry"
)

func TestWebsocketNextCandidateCapabilityRejectionReleasesReservedInput(t *testing.T) {
	h, _, _ := websocketTestHandler(t, "http://127.0.0.1:1", channel.CLIProxyAPI)
	h.websocketLimits.input = 1 << 20
	h.websocketLimits.globalInput = 1 << 20
	snapshot := h.manager.Current()
	key := snapshot.AccessKeysByID[1]
	group := snapshot.Groups[1]
	group.ParameterOverrides, _ = parameteroverride.Compile([]any{map[string]any{"set": map[string]any{"instructions": strings.Repeat("x", 128)}}})
	snapshot.Groups[1] = group
	for _, operations := range snapshot.ExecutionCandidates {
		for _, byKey := range operations {
			for _, targets := range byKey {
				for i := range targets {
					if targets[i].GroupID == group.ID {
						targets[i].ResolvedTarget.ResponsesWebsocket = execution.WebsocketCapabilities{Native: true, Continuation: true, Prewarm: true}
					}
				}
			}
		}
	}
	body := []byte(`{"type":"response.create","model":"public","input":"hello","store":true}`)
	original, err := inspectWebsocketRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	model := original.metadata.Model
	query := scheduler.Query{ClientProtocol: protocol.OpenAIResponses, Operation: execution.OperationResponsesCreate, RouteRequirement: execution.RouteRequirementNative, ResponsesStorePreference: original.metadata.ResponsesStorePreference, ExternalModel: model, AccessKey: key, ResponsesWebsocket: &execution.WebsocketCapabilities{}, AllowedCredentialIDs: map[uint]struct{}{1: {}}}
	refs := h.registry.(*state.CredentialRegistry).CaptureActiveCredentialRefs([]uint{1})
	if len(refs) != 1 {
		t.Fatalf("refs=%+v", refs)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	wsServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		_, _, _ = conn.ReadMessage()
	}))
	defer wsServer.Close()
	client, _, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(wsServer.URL, "http"), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = client.Close() }()
	h.forwarder = websocketScriptForwarder{open: func(context.Context, ForwardInput) (execution.WebsocketSession, execution.WebsocketResult) {
		t.Fatal("unexpected upstream open")
		return nil, execution.WebsocketResult{}
	}}
	req := httptest.NewRequest(http.MethodGet, "/v1/responses", nil)
	s := &websocketConnection{handler: h, conn: client, request: req, ctx: ctx, cancel: cancel, write: make(chan struct{}, 1), firstRequest: time.NewTimer(time.Hour)}
	recorder := newRequestRecorder(nil, "req", time.Now(), 1, protocol.OpenAIResponses, time.Now)
	access := &requestAccessQuotaAdmission{}
	prepared := websocketTurnPreparation{snapshot: snapshot, key: key, original: original, query: query, allowedCredentialRefs: map[uint]state.CredentialRef{1: refs[0]}}
	s.runTurnAttempts(websocketTurn{lane: "lane", body: body}, prepared, websocketTurnExecution{recorder: recorder, admission: access})
	if recorder.outcome.errorCode != reasonWebsocketCapability.Code {
		t.Fatalf("outcome error=%q, want %q", recorder.outcome.errorCode, reasonWebsocketCapability.Code)
	}
	if s.inputBytes != 0 || h.websocketBudget.input != 0 {
		t.Fatalf("input leaked after capability rejection: conn=%d global=%d", s.inputBytes, h.websocketBudget.input)
	}
}

func TestWebsocketInvokeAttemptCancellationPreservesDispatchEvidence(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	s := &websocketConnection{ctx: ctx}
	st := &websocketTurnAttemptState{conn: s}
	attempt := &websocketPreparedAttempt{wsResult: execution.WebsocketResult{
		DispatchState: execution.DispatchMaybeSent,
		Header:        http.Header{"X-Upstream": {"kept"}},
		Error:         &execution.ErrorEvidence{Kind: execution.ErrorKindTransport, Code: "upstream_transport_error"},
	}}
	result := st.invokeWebsocketAttempt(websocketAttemptInvocation{attempt: attempt, ctx: context.Background()})
	if result.DispatchState != execution.DispatchMaybeSent {
		t.Fatalf("DispatchState=%q, want %q", result.DispatchState, execution.DispatchMaybeSent)
	}
	if got := result.Header.Get("X-Upstream"); got != "kept" {
		t.Fatalf("header=%q, want kept", got)
	}
	if result.ExecutionError == nil || result.ExecutionError.Kind != execution.ErrorKindCanceled || result.ExecutionError.Code != "websocket_canceled" {
		t.Fatalf("ExecutionError=%+v", result.ExecutionError)
	}
}

func TestWebsocketErrorPreservesLaneAndRedactsSecrets(t *testing.T) {
	const lane = "gl-stream123"
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err = conn.ReadMessage(); err != nil {
			return
		}
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"error","stream_id":"gl-stream123","status":400,"error":{"code":"invalid_request_error","message":"invalid input for upstream-key"}}`))
		_, _, _ = conn.ReadMessage()
	}))
	defer upstream.Close()
	_, engine, _ := websocketTestHandler(t, upstream.URL+"/v1", channel.OpenAI)
	server := httptest.NewServer(engine)
	defer server.Close()
	conn := dialGatewayWebsocket(t, server.URL)
	if err := conn.WriteJSON(map[string]any{"type": "response.create", "stream_id": lane, "model": "public", "input": "hello"}); err != nil {
		t.Fatal(err)
	}
	_, body, err := conn.ReadMessage()
	if err != nil {
		t.Fatal(err)
	}
	var event struct {
		Type     string `json:"type"`
		StreamID string `json:"stream_id"`
	}
	if err := json.Unmarshal(body, &event); err != nil {
		t.Fatal(err)
	}
	if event.Type != "error" || event.StreamID != lane || strings.Contains(string(body), "upstream-key") {
		t.Fatalf("error routing/redaction failed: %s", body)
	}
}

func TestWebsocketCommittedRateLimitKeepsCandidateUsable(t *testing.T) {
	for _, payload := range []string{
		`{"type":"error","status":429,"error":{"code":"rate_limit_exceeded","message":"model rate limit"}}`,
		`{"type":"response.failed","response":{"id":"resp_limited","object":"response","status":"failed","error":{"code":"rate_limit_exceeded","message":"model rate limit"}}}`,
	} {
		t.Run(payload, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				conn, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
				if err != nil {
					return
				}
				defer func() { _ = conn.Close() }()
				if _, _, err = conn.ReadMessage(); err != nil {
					return
				}
				_ = conn.WriteMessage(websocket.TextMessage, []byte(payload))
				_, _, _ = conn.ReadMessage()
			}))
			defer upstream.Close()
			h, engine, _ := websocketTestHandler(t, upstream.URL+"/v1", channel.OpenAI)
			sink := &recordingRequestLogSink{}
			h.requestLogSink = sink
			server := httptest.NewServer(engine)
			defer server.Close()
			conn := dialGatewayWebsocket(t, server.URL)
			if err := conn.WriteJSON(map[string]any{"type": "response.create", "model": "public", "input": "hello"}); err != nil {
				t.Fatal(err)
			}
			if _, _, err := conn.ReadMessage(); err != nil {
				t.Fatal(err)
			}
			attempts := waitWebsocketLogs(t, sink, 1)[0].Attempts
			// dev 没有模型级冷却运行态：错误事件已下发后，既有法官规则把
			// 额度错误归类为 rate_limited 并停在 safety.committed，不冷却凭据。
			if len(attempts) != 1 || attempts[0].FailureCategory != telemetry.FailureCategoryRateLimited ||
				attempts[0].RetryDirective != telemetry.RetryNone || attempts[0].Effect != telemetry.EffectNone {
				t.Fatalf("committed rate limit classification = %+v", attempts)
			}
			registry := h.registry.(*state.CredentialRegistry)
			if until, _ := registry.CredentialCooldownUntil(1); !until.IsZero() {
				t.Fatal("committed model rate limit cooled the entire credential")
			}
			if views := registry.EntryRuntimeSnapshot(); len(views) != 0 {
				t.Fatalf("committed rate limit cooled a route entry: %+v", views)
			}
		})
	}
}

func TestWebsocketInvalidTurnsConsumeRPM(t *testing.T) {
	h, engine, input := websocketTestHandler(t, "http://127.0.0.1:1", channel.OpenAI)
	input.AccessKeys[0].RPMLimit = 1
	if _, err := h.manager.Publish(input); err != nil {
		t.Fatal(err)
	}
	h.limiter = ratelimit.NewAccessKeyRPM()
	server := httptest.NewServer(engine)
	defer server.Close()
	conn := dialGatewayWebsocket(t, server.URL)
	for index, want := range []string{reasonInvalidProtocolRequest.Code, reasonAccessKeyRateLimited.Code} {
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"response.create"}`)); err != nil {
			t.Fatal(err)
		}
		var event struct {
			Error struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		if err := conn.ReadJSON(&event); err != nil {
			t.Fatal(err)
		}
		if event.Error.Code != want {
			t.Fatalf("turn %d: code=%s want=%s", index+1, event.Error.Code, want)
		}
	}
}

func TestWebsocketHandshakeUsesFirstByteBudget(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(150 * time.Millisecond)
		conn, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err = conn.ReadMessage(); err != nil {
			return
		}
		_ = conn.WriteMessage(websocket.TextMessage, websocketCompleted("resp_slow_handshake", ""))
		_, _, _ = conn.ReadMessage()
	}))
	defer upstream.Close()
	h, engine, _ := websocketTestHandler(t, upstream.URL+"/v1", channel.OpenAI)
	group := h.manager.Current().Groups[1]
	group.Timeouts.FirstByte, group.Timeouts.Request = 20*time.Millisecond, time.Second
	h.manager.Current().Groups[1] = group
	h.manager.Current().Settings.RetryCount = 0
	server := httptest.NewServer(engine)
	defer server.Close()
	conn := dialGatewayWebsocket(t, server.URL)
	started := time.Now()
	if err := conn.WriteJSON(map[string]any{"type": "response.create", "model": "public", "input": "hello"}); err != nil {
		t.Fatal(err)
	}
	var event struct {
		Type  string `json:"type"`
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := conn.ReadJSON(&event); err != nil {
		t.Fatal(err)
	}
	if elapsed := time.Since(started); elapsed > 120*time.Millisecond || event.Type != "error" || event.Error.Code != reasonUpstreamTimeout.Code {
		t.Fatalf("first byte excludes handshake: elapsed=%s event=%+v", elapsed, event)
	}
}

func TestWebsocketInvalidFirstTurnKeepsUnboundDeadline(t *testing.T) {
	h, engine, _ := websocketTestHandler(t, "http://127.0.0.1:1", channel.OpenAI)
	h.websocketLimits.firstRequest = 30 * time.Millisecond
	server := httptest.NewServer(engine)
	defer server.Close()
	conn := dialGatewayWebsocket(t, server.URL)
	if err := conn.WriteMessage(websocket.TextMessage, []byte(`{}`)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := conn.ReadMessage(); err != nil {
		t.Fatal(err)
	}
	_ = conn.SetReadDeadline(time.Now().Add(time.Second))
	if _, _, err := conn.ReadMessage(); !websocket.IsCloseError(err, websocket.CloseGoingAway) {
		t.Fatalf("unbound connection did not expire: %v", err)
	}
}

func TestWebsocketNamedStreamLimitPreservesExistingLanes(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		for index := 0; ; index++ {
			var request struct {
				StreamID string `json:"stream_id"`
			}
			if conn.ReadJSON(&request) != nil {
				return
			}
			if conn.WriteMessage(websocket.TextMessage, websocketCompleted("resp_"+strconv.Itoa(index), request.StreamID)) != nil {
				return
			}
		}
	}))
	defer upstream.Close()
	_, engine, _ := websocketTestHandler(t, upstream.URL+"/v1", channel.OpenAI)
	server := httptest.NewServer(engine)
	defer server.Close()
	conn := dialGatewayWebsocket(t, server.URL)
	for index := 0; index < 35; index++ {
		lane := "lane_" + strconv.Itoa(index)
		switch index {
		case 33:
			lane = "lane_0"
		case 34:
			lane = ""
		}
		request := map[string]any{"type": "response.create", "model": "public", "input": "hello"}
		if lane != "" {
			request["stream_id"] = lane
		}
		if err := conn.WriteJSON(request); err != nil {
			t.Fatal(err)
		}
		var event struct {
			Type     string `json:"type"`
			StreamID string `json:"stream_id"`
			Error    struct {
				Code string `json:"code"`
			} `json:"error"`
		}
		if err := conn.ReadJSON(&event); err != nil {
			t.Fatalf("turn %d closed existing lanes: %v", index, err)
		}
		if index == 32 {
			if event.Type != "error" || event.StreamID != lane || event.Error.Code != "websocket_stream_limit_reached" {
				t.Fatalf("limit error lost scope: %+v", event)
			}
		} else if event.Type != "response.completed" || event.StreamID != lane {
			t.Fatalf("existing lane failed: %+v", event)
		}
	}
}
