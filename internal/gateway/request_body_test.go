package gateway

import (
	"bytes"
	"context"
	"errors"
	"github.com/gin-gonic/gin"
	"gpt-load/internal/execution"
	"gpt-load/internal/platform/contentcoding"
	"io"
	"net/http/httptest"
	"os"
	"runtime"
	"strings"
	"sync"
	"testing"
)

func TestRequestBodySpillFailure(t *testing.T) {
	forwarder := &scriptedForwarder{results: []UpstreamResult{successScriptedResult()}}
	engine, _, _, _ := newRequestLogHandlerTestRuntime(t, forwarder, &recordingAccessKeyRPMLimiter{}, &recordingRequestLogSink{}, "sk-one")
	missing := t.TempDir() + "/missing"
	t.Setenv("TMPDIR", missing)
	t.Setenv("TMP", missing)
	raw := []byte(`{"model":"gpt-4o","keep":"` + strings.Repeat("a", 2<<20) + `"}`)
	encoded := encodeContentCodingForGatewayTest(t, contentcoding.Gzip, raw)
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(encoded))
	req.Header.Set("Content-Encoding", "gzip")
	req.Header.Set("Authorization", "Bearer gl-client")
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, req)
	if sharedBodies.used.Load() != 0 {
		t.Fatal("decoder leaked budget")
	}
	if !strings.Contains(w.Body.String(), "request_body_storage_unavailable") || w.Code != 503 || len(forwarder.inputs) != 0 {
		t.Fatalf("storage error: status=%d attempts=%d", w.Code, len(forwarder.inputs))
	}
}

func TestRequestBodySpillBudget(t *testing.T) {
	pool := bodyBudget{limit: 4096}
	var wg sync.WaitGroup
	stores := make([]requestBody, 32)
	for i := range stores {
		wg.Go(func() {
			s := &stores[i]
			s.budget = &pool
			if _, err := s.Write(make([]byte, 1024)); err != nil {
				t.Error(err)
			}
			if pool.used.Load() > pool.limit {
				t.Error("over budget")
			}
		})
	}
	wg.Wait()
	total := 0
	for i := range stores {
		s := &stores[i]
		total += cap(s.memory)
		if s.file == nil && len(s.memory) != 1024 {
			t.Fatal("lost payload")
		}
		s.close()
	}
	if total != 4096 || pool.used.Load() != 0 {
		t.Fatalf("capacity=%d remaining=%d", total, pool.used.Load())
	}
}

func TestRequestBodySpillContent(t *testing.T) {
	data := bytes.Repeat([]byte("abcdef"), 200000)
	for _, encoding := range []contentcoding.Encoding{contentcoding.Identity, contentcoding.Gzip, contentcoding.Deflate, contentcoding.Brotli, contentcoding.Zstd} {
		t.Run(string(encoding), func(t *testing.T) {
			raw := data
			if encoding != contentcoding.Identity {
				raw = encodeContentCodingForGatewayTest(t, encoding, data)
			}
			req := httptest.NewRequest("POST", "/", bytes.NewReader(raw))
			req.ContentLength = -1
			s := requestBody{budget: &sharedBodies}
			defer s.close()
			got, err := s.read(req, encoding, maxRequestBodyBytes, maxRequestBodyBytes)
			if err != nil || s.file == nil || cap(s.memory) != 0 || !bytes.Equal(got, data) {
				t.Fatalf("spill: %d bytes, %v", len(got), err)
			}
			file := s.file
			if _, err := os.Stat(file.Name()); runtime.GOOS != "windows" && !os.IsNotExist(err) {
				t.Error("file still named")
			}
			s.close()
			if _, err := file.Stat(); !errors.Is(err, os.ErrClosed) || s.mapped != nil {
				t.Fatalf("spill not closed: %v", err)
			}
		})
	}
}

func TestRequestBodySpillSmall(t *testing.T) {
	missing := t.TempDir() + "/missing"
	t.Setenv("TMPDIR", missing)
	t.Setenv("TMP", missing)
	s := requestBody{budget: &sharedBodies}
	defer s.close()
	got, err := s.read(newAdmissionRequest("POST", "/", "small"), contentcoding.Identity, 5, 5)
	if err != nil || s.file != nil || string(got) != "small" {
		t.Fatalf("small: %q %v", got, err)
	}
}

func TestRequestBodySpillRetry(t *testing.T) {
	f := &scriptedForwarder{results: []UpstreamResult{
		{DispatchState: execution.DispatchMaybeSent, ResponseStarted: true, StatusCode: 403,
			ExecutionError: &execution.ErrorEvidence{
				Kind: execution.ErrorKindHTTP, Hint: execution.FailureHintCandidateUnavailable,
				StatusCode: 403, ReplaySafety: execution.ReplaySafetyRejectedBeforeProcessing,
			}}, successScriptedResult(),
	}}
	engine, _, _, _ := newRequestLogHandlerTestRuntime(t, f, &recordingAccessKeyRPMLimiter{}, &recordingRequestLogSink{}, "sk-first", "sk-second")
	raw := `{"model":"gpt-4o","keep":"` + strings.Repeat("b", 2<<20) + `"}`
	f.onCall = func(i int) {
		if string(f.inputs[i].Request.Body) != raw {
			t.Errorf("attempt %d changed", i)
		}
	}
	req := newAdmissionRequest("POST", "/v1/chat/completions", raw)
	req.Header.Set("Authorization", "Bearer gl-client")
	w := httptest.NewRecorder()
	engine.ServeHTTP(w, req)
	if w.Code != 200 || len(f.inputs) != 2 {
		t.Fatalf("status=%d attempts=%d", w.Code, len(f.inputs))
	}
}

func TestRequestBodySpillCleanup(t *testing.T) {
	f := &scriptedForwarder{}
	engine, _, _, _ := newRequestLogHandlerTestRuntime(t, f, &recordingAccessKeyRPMLimiter{}, &recordingRequestLogSink{}, "sk-one")
	for _, end := range []error{context.Canceled, requestBodyTimeoutError{}, io.EOF} {
		ctx, cancel := context.WithCancel(context.Background())
		req := newAdmissionRequest("POST", "/v1/chat/completions", "{").WithContext(ctx)
		req.Header.Set("Authorization", "Bearer gl-client")
		req.Body = io.NopCloser(io.MultiReader(strings.NewReader("{"), endReader{cancel, end}))
		engine.ServeHTTP(httptest.NewRecorder(), req)
		cancel()
		if sharedBodies.used.Load() != 0 {
			t.Fatal("budget leaked")
		}
	}
	s := requestBody{budget: &bodyBudget{}}
	if _, err := s.Write([]byte("file")); err != nil {
		t.Fatal(err)
	}
	file := s.file
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Write([]byte("more")); !errors.Is(err, errBodyStorage) {
		t.Fatalf("write failure: %v", err)
	}
	s.close()
}

type endReader struct {
	cancel context.CancelFunc
	err    error
}

func (r endReader) Read([]byte) (int, error) {
	if r.err == context.Canceled {
		r.cancel()
	}
	return 0, r.err
}

func TestRequestBodySpillContentDeferredCapture(t *testing.T) {
	factory := &blockingCaptureFactory{started: make(chan struct{}), release: make(chan struct{})}
	raw := bytes.Repeat([]byte("x"), 5<<20)
	ctx := gin.CreateTestContextOnly(httptest.NewRecorder(), gin.New())
	ctx.Request = httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(raw))
	captureDataPlaneRequest(&Handler{captureFactory: factory}, ctx)
	<-factory.started
	s := requestBody{budget: &sharedBodies}
	defer s.close()
	_, err := s.read(ctx.Request, contentcoding.Identity, maxRequestBodyBytes, maxRequestBodyBytes)
	_ = finalizeDataPlaneCapture(ctx)
	close(factory.release)
	if err != nil {
		t.Fatal(err)
	}
	if !waitForCapture(t, func() bool { session, _ := factory.snapshot(); return session != nil && session.isWaited() }) {
		t.Fatal("capture did not drain")
	}
	session, _ := factory.snapshot()
	session.mu.Lock()
	defer session.mu.Unlock()
	if len(session.attempts) != 1 {
		t.Fatalf("attempts=%d", len(session.attempts))
	}
	a := session.attempts[0]
	a.mu.Lock()
	defer a.mu.Unlock()
	if !bytes.Contains(a.request, raw) {
		t.Fatalf("incomplete capture: %d bytes", len(a.request))
	}
}
