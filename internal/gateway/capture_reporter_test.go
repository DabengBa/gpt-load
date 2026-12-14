package gateway

import (
	"bytes"
	"errors"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"gpt-load/internal/platform/capturebudget"
)

type captureReporterTestRecorder struct {
	mu                                    sync.Mutex
	session, attempt, budget, queue, body int
}

func (r *captureReporterTestRecorder) RecordDroppedSession() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.session++
}
func (r *captureReporterTestRecorder) RecordDroppedAttempt() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.attempt++
}
func (r *captureReporterTestRecorder) RecordDroppedBudget() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.budget++
}
func (r *captureReporterTestRecorder) RecordDroppedQueueFull() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.queue++
}
func (r *captureReporterTestRecorder) RecordDroppedBodyLimit() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.body++
}

type captureReporterTestFactory struct {
	reporter *captureReporterTestRecorder
	admit    bool
}

func (f *captureReporterTestFactory) CaptureReporter() CaptureBudgetReporter { return f.reporter }
func (f *captureReporterTestFactory) CanStartSession() bool                  { return f.admit }
func (f *captureReporterTestFactory) StartSession(CaptureSessionMetadata) (CaptureSession, error) {
	return nil, errors.New("disabled")
}

func TestCaptureReporterSessionAdmission(t *testing.T) {
	r := &captureReporterTestRecorder{}
	f := &captureReporterTestFactory{reporter: r}
	gin.SetMode(gin.TestMode)
	c := gin.CreateTestContextOnly(httptest.NewRecorder(), gin.New())
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString("body"))
	captureDataPlaneRequest(&Handler{captureFactory: f}, c)
	captureDataPlaneRequest(&Handler{captureFactory: f}, c)
	if value, exists := c.Get(captureContextKey); !exists || value != nil || r.session != 1 {
		t.Fatalf("rejected session: exists=%v value=%v drops=%d", exists, value, r.session)
	}
}

func TestCaptureReporterBudgetFailureRetainsAcceptedBytes(t *testing.T) {
	r := &captureReporterTestRecorder{}
	budget := capturebudget.New(4)
	a := newDeferredCaptureAttempt(budget)
	a.reporter = r
	if err := a.AppendRequestBody([]byte("body")); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() { defer wg.Done(); _ = a.AppendRequestBody([]byte("x")) }()
	}
	wg.Wait()
	if !errors.Is(a.captureFailure(), errCaptureBudgetFull) || r.budget != 1 || r.attempt != 1 || budget.Pending() != 4 {
		t.Fatalf("failure=%v budget drops=%d attempt drops=%d pending=%d", a.captureFailure(), r.budget, r.attempt, budget.Pending())
	}
	a.setTarget(nil, nil)
	a.Wait()
	if budget.Pending() != 0 {
		t.Fatalf("pending=%d", budget.Pending())
	}
}

func TestCaptureReporterQueueAndBodyLimits(t *testing.T) {
	for _, kind := range []string{"queue", "body"} {
		t.Run(kind, func(t *testing.T) {
			r := &captureReporterTestRecorder{}
			budget := capturebudget.New(1)
			a := newDeferredCaptureAttempt(budget)
			a.reporter = r
			if kind == "queue" {
				for range maxCaptureQueueEvents {
					if err := a.enqueue(func(CaptureAttempt) error { return nil }); err != nil {
						t.Fatal(err)
					}
				}
			} else {
				a.bodyBytes = maxCaptureBodyBytes
			}
			err := a.AppendRequestBody([]byte("xx"))
			want := errCaptureBodyLimit
			if kind == "queue" {
				want = errCaptureQueueFull
			}
			if !errors.Is(err, want) || r.attempt != 1 || r.budget != 0 || r.queue+r.body != 1 || budget.Pending() != 0 {
				t.Fatalf("err=%v counters=%+v pending=%d", err, r, budget.Pending())
			}
			a.setTarget(nil, nil)
			a.Wait()
		})
	}
}

type captureReporterBlockedFailure struct {
	captureTestAttempt
	entered, release chan struct{}
}

func (a *captureReporterBlockedFailure) AppendResponseBody([]byte) error {
	close(a.entered)
	<-a.release
	return errors.New("last write failed")
}

func TestCaptureReporterLastEventFailureFailsSession(t *testing.T) {
	r := &captureReporterTestRecorder{}
	budget := capturebudget.New(8)
	a := newDeferredCaptureAttempt(budget)
	a.reporter = r
	target := &captureReporterBlockedFailure{entered: make(chan struct{}), release: make(chan struct{})}
	a.setTarget(target, nil)
	if err := a.AppendResponseBody([]byte("last")); err != nil {
		t.Fatal(err)
	}
	<-target.entered
	session := &captureTestSession{}
	capture := &dataPlaneCapture{session: session, clientAttempt: a}
	done := make(chan struct{})
	go func() { capture.finishSession(); close(done) }()
	close(target.release)
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("finish blocked")
	}
	if session.completed || session.failed == nil || target.completed || target.failed == nil || r.attempt != 1 || budget.Pending() != 0 {
		t.Fatalf("session completed=%v failed=%v; attempt completed=%v failed=%v; drops=%d pending=%d", session.completed, session.failed, target.completed, target.failed, r.attempt, budget.Pending())
	}
}

func TestCaptureReporterObserverRejectDoesNotClone(t *testing.T) {
	for _, response := range []bool{false, true} {
		a := newDeferredCaptureAttempt(capturebudget.New(1))
		observer := newCaptureHTTPObserver(a, "id")
		data := make([]byte, 4<<20)
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		if response {
			observer.ObserveResponseBody("id", data)
		} else {
			observer.ObserveRequestBody("id", data)
		}
		runtime.ReadMemStats(&after)
		if allocated := after.TotalAlloc - before.TotalAlloc; allocated >= 2<<20 {
			t.Fatalf("response=%v allocated=%d", response, allocated)
		}
		if !errors.Is(a.captureFailure(), errCaptureBudgetFull) {
			t.Fatalf("failure=%v", a.captureFailure())
		}
		a.setTarget(nil, nil)
		a.Wait()
	}
}
