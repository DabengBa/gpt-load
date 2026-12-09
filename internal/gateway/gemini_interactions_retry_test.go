package gateway

import (
	"context"
	"net/http"
	"testing"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/state"
	"gpt-load/internal/testutil/channeltest"
)

func TestConvertedInteractionsResponsesRecoveryDoesNotReplay(t *testing.T) {
	calls := 0
	executor := fakeExecutionExecutor{stream: func(_ context.Context, _ execution.AttemptSpec, sink execution.StreamSink) execution.StreamResult {
		calls++
		_ = sink(execution.StreamEvent{Sequence: 1, Kind: execution.StreamEventReady, StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}})
		return execution.StreamResult{DispatchState: execution.DispatchMaybeSent, ResponseStarted: true, StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Error: &execution.ErrorEvidence{Kind: execution.ErrorKindProvider, OriginHint: execution.ErrorOriginUpstream, Code: "invalid_encrypted_content", Summary: "encrypted content could not be verified"}}
	}}
	engine, handler := newBufferedResponsesFramingRuntime(t, NewExecutionForwarder(executor), 3, dialectGatewayGroup{id: 1, name: "only", upstreamURL: "https://unused.example", apiKeys: []string{"sk-first"}})
	_, err := handler.manager.Publish(state.CompileInput{
		SystemSettings: config.Settings{state.SettingRetryCount: 3}, ChannelRegistry: channeltest.NewRegistry(t),
		Groups:      []state.GroupConfig{{ID: 1, Name: "interactions", ChannelID: channel.GeminiInteractions, Params: []byte(`{}`), Enabled: true, Models: []state.ModelConfig{{ID: "gpt-4o"}}}},
		Credentials: []state.CredentialConfig{testCredentialConfig(1, 1)},
		AccessKeys:  []state.AccessKeyConfig{{ID: 1, Name: "client", KeyHash: handler.encryption.Hash("gl-client"), Status: state.AccessKeyStatusActive}},
	})
	if err != nil {
		t.Fatal(err)
	}
	body := append([]byte(`{"stream":true,"store":false,`), []byte(recoveryHistory)[1:]...)
	performBufferedResponsesFramingRequest(t, engine, string(body))
	if calls != 1 {
		t.Fatalf("upstream attempts = %d, want 1", calls)
	}
}
