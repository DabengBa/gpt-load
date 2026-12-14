package gateway

import (
	"context"
	"strings"
	"testing"

	"gpt-load/internal/execution"
	"gpt-load/internal/state"
)

func TestCaptureForwardTemplateHeader(t *testing.T) {
	underlying := &captureTestAttempt{}
	wrapped := &credentialHeaderCaptureAttempt{CaptureAttempt: underlying, names: state.CaptureCredentialHeaders(state.HeaderRules{Set: map[string]string{"X-Custom": "${API_KEY}"}})}
	if err := wrapped.AppendRequestHeaders([]byte("X-Custom: secret\r\nX-Normal: ordinary\r\n")); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(underlying.request), "secret") || !strings.Contains(string(underlying.request), "ordinary") {
		t.Fatalf("headers: %q", underlying.request)
	}
}

func TestCaptureForwardCredentialID(t *testing.T) {
	for _, tc := range []struct {
		id   uint
		want string
	}{{42, "42"}, {0, ""}} {
		session := &captureTestSession{}
		capture := &dataPlaneCapture{session: session}
		attempt, observer, _, ok := capture.beginForward(context.Background(), ForwardInput{
			AttemptID: "credential-test", Credential: execution.NewCredentialSnapshot(tc.id, 0, 0, nil),
		})
		if !ok || attempt == nil {
			t.Fatal("capture attempt not started")
		}
		capture.finishForward(attempt, observer, UpstreamResult{DispatchState: execution.DispatchNotSent})
		if !waitForCapture(t, session.attemptTerminal) {
			t.Fatal("capture attempt not finished")
		}
		got := session.attemptByID("credential-test").metadata.Fields["credential_id"]
		if got != tc.want {
			t.Fatalf("credential_id = %q, want %q", got, tc.want)
		}
	}
}
