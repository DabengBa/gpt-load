package gateway

import (
	"bytes"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/platform/capturebudget"
)

func TestDeferredCaptureAttemptHoldsBudgetUntilTargetReturns(t *testing.T) {
	budget := capturebudget.New(8)
	attempt := newDeferredCaptureAttempt(budget)
	release := make(chan struct{})
	entered := make(chan struct{})
	attempt.setTarget(&captureTestAttempt{bodyBlock: release, bodyEntered: entered}, nil)

	if err := attempt.AppendResponseBody([]byte("abcd")); err != nil {
		t.Fatal(err)
	}
	if got := budget.Pending(); got != 4 {
		t.Fatalf("Pending() after enqueue = %d, want 4", got)
	}
	if err := attempt.AppendResponseBody([]byte("efghi")); err == nil {
		t.Fatal("body event above pending budget was accepted")
	}
	if got := budget.Pending(); got != 4 {
		t.Fatalf("Pending() after rejection = %d, want 4", got)
	}

	<-entered
	if got := budget.Pending(); got != 4 {
		t.Fatalf("Pending() while target is processing = %d, want 4", got)
	}
	close(release)
	attempt.Wait()
	if got := budget.Pending(); got != 0 {
		t.Fatalf("Pending() after target returned = %d, want 0", got)
	}
}

func TestDeferredCaptureAttemptReleasesBudgetWhenTargetUnavailable(t *testing.T) {
	budget := capturebudget.New(4)
	attempt := newDeferredCaptureAttempt(budget)
	if err := attempt.AppendResponseBody([]byte("body")); err != nil {
		t.Fatal(err)
	}
	if got := budget.Pending(); got != 4 {
		t.Fatalf("Pending() after enqueue = %d, want 4", got)
	}
	attempt.setTarget(nil, errors.New("target unavailable"))
	attempt.Wait()
	if got := budget.Pending(); got != 0 {
		t.Fatalf("Pending() with unavailable target = %d, want 0", got)
	}
}

func TestCaptureBudgetRejectionDoesNotChangeForwardedResponse(t *testing.T) {
	budget := capturebudget.New(1)
	attempt := newDeferredCaptureAttempt(budget)
	attempt.setTarget(&captureTestAttempt{}, nil)
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	context := gin.CreateTestContextOnly(recorder, gin.New())
	writer := newCaptureResponseWriter(context.Writer, attempt)

	body := []byte("forwarded")
	n, err := writer.Write(body)
	if err != nil || n != len(body) {
		t.Fatalf("downstream Write = (%d, %v), want (%d, nil)", n, err, len(body))
	}
	attempt.Wait()
	if got := recorder.Body.String(); got != string(body) {
		t.Fatalf("downstream body = %q, want %q", got, body)
	}
	if got := budget.Pending(); got != 0 {
		t.Fatalf("Pending() after drain = %d, want 0", got)
	}
}

func TestHandlerSetCaptureBudgetWiresDeferredCapture(t *testing.T) {
	budget := capturebudget.New(16)
	handler := &Handler{captureFactory: &captureTestFactory{}}
	handler.SetCaptureBudget(budget)
	if handler.captureBudget != budget {
		t.Fatal("SetCaptureBudget did not store the shared budget")
	}

	gin.SetMode(gin.TestMode)
	context := gin.CreateTestContextOnly(httptest.NewRecorder(), gin.New())
	context.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString("body"))
	captureDataPlaneRequest(handler, context)
	capture := captureFromContext(context)
	if capture == nil || capture.captureBudget != budget {
		t.Fatal("capture middleware did not receive the handler budget")
	}
	if err := finalizeDataPlaneCapture(context); err != nil {
		t.Fatal(err)
	}
}
