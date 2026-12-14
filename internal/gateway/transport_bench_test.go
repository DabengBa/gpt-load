package gateway

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"runtime/metrics"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/providers/utils"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/valyala/fasthttp"
	"gpt-load/internal/platform/capturebudget"
)

// Run explicitly: GPTLOAD_SSE_DURATION=120s go test ./internal/gateway -run TestTransportSSE -timeout 35m -v
// Only the upstream transport varies. Measure before downstream buffering.
func TestTransportSSE(t *testing.T) {
	raw := os.Getenv("GPTLOAD_SSE_DURATION")
	if raw == "" {
		t.Skip("opt-in upstream experiment")
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		t.Fatal("expected positive duration")
	}
	for _, mode := range []string{"fast", "h1", "h2"} {
		for _, n := range []int{1, 10, 50, 100} {
			t.Run(fmt.Sprintf("%s/%d", mode, n), func(t *testing.T) { runSSEExperiment(t, mode, n, d) })
		}
	}
}

type benchCaptureSink struct {
	bareCaptureAttempt
	delay time.Duration
}

func (s *benchCaptureSink) AppendResponseBody([]byte) error { time.Sleep(s.delay); return nil }

func runSSEExperiment(t *testing.T, mode string, n int, d time.Duration) {
	var accepted, active, peak, h2, reused, handshakes atomic.Int64
	var stallTLS atomic.Bool
	var open, waitingHits atomic.Int64
	poolReady := make(chan struct{}, n)
	poolRelease := make(chan struct{})
	type seenKey struct{}
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Context().Value(seenKey{}).(*atomic.Bool).Swap(true) {
			reused.Add(1)
		}
		if r.ProtoMajor == 2 {
			h2.Add(1)
		}
		a := active.Add(1)
		defer active.Add(-1)
		for old := peak.Load(); old < a; old = peak.Load() {
			if peak.CompareAndSwap(old, a) {
				break
			}
		}
		if _, err := io.Copy(io.Discard, r.Body); err != nil {
			return
		}
		switch r.URL.Path {
		case "/hold":
			poolReady <- struct{}{}
			select {
			case <-poolRelease:
			case <-r.Context().Done():
				return
			}
		case "/waiting":
			waitingHits.Add(1)
		}
		wait := func(delay time.Duration) bool {
			select {
			case <-r.Context().Done():
				return false
			case <-time.After(delay):
				return true
			}
		}
		if r.URL.Path == "/headers" && !wait(time.Second) {
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		flush := w.(http.Flusher).Flush
		flush()
		if r.URL.Path == "/first" && !wait(time.Second) {
			return
		}
		if _, err := fmt.Fprint(w, "data: {\"role\":\"assistant\"}\n\n"); err != nil {
			return
		}
		flush()
		if r.URL.Path == "/think" && !wait(2*time.Second) {
			return
		}
		end := time.Now().Add(d)
		for {
			if _, err := fmt.Fprint(w, "data: {\"content\":\"x\"}\n\n"); err != nil {
				return
			}
			flush()
			if r.URL.Path != "/long" || time.Now().After(end) || !wait(250*time.Millisecond) {
				return
			}
		}
	}))
	server.EnableHTTP2 = true
	server.Config.HTTP2 = &http.HTTP2Config{MaxConcurrentStreams: n}
	server.Config.ConnContext = func(ctx context.Context, _ net.Conn) context.Context {
		return context.WithValue(ctx, seenKey{}, new(atomic.Bool))
	}
	server.TLS = &tls.Config{GetConfigForClient: func(*tls.ClientHelloInfo) (*tls.Config, error) {
		handshakes.Add(1)
		if stallTLS.Load() {
			time.Sleep(400 * time.Millisecond)
		}
		return nil, nil
	}}
	server.Config.ConnState = func(_ net.Conn, s http.ConnState) {
		switch s {
		case http.StateNew:
			accepted.Add(1)
			open.Add(1)
		case http.StateClosed:
			open.Add(-1)
		}
	}
	server.StartTLS()
	defer server.Close()
	roots := x509.NewCertPool()
	roots.AddCert(server.Certificate())
	cfg := &tls.Config{RootCAs: roots}
	const idle = 90 * time.Second
	tr := &http.Transport{TLSClientConfig: cfg.Clone(), ForceAttemptHTTP2: mode == "h2", MaxIdleConns: n, MaxIdleConnsPerHost: n, MaxConnsPerHost: n, IdleConnTimeout: idle, TLSHandshakeTimeout: 10 * time.Second, DialContext: (&net.Dialer{Timeout: 10 * time.Second}).DialContext, DisableCompression: true}
	client := &http.Client{Transport: tr}
	fast := utils.ConfigureDialer(&fasthttp.Client{TLSConfig: cfg.Clone(), StreamResponseBody: true, MaxConnsPerHost: n, MaxConnWaitTimeout: time.Second, MaxIdleConnDuration: idle, MaxIdemponentCallAttempts: 1}, true)
	closeIdle := func() { tr.CloseIdleConnections(); fast.CloseIdleConnections() }
	defer closeIdle()
	body := []byte(`{"stream":true}`)
	large := bytes.Repeat([]byte(" "), 1<<20)
	large = append(large, body...)
	budget := capturebudget.New(64 << 20)
	type sample struct {
		header, event, token time.Duration
		gaps                 []time.Duration
	}
	do := func(ctx context.Context, path string, out *sample) error {
		start := time.Now()
		data := body
		if path == "large" {
			data = large
		}
		var cap *deferredCaptureAttempt
		if path == "capture" || path == "slow" || path == "full" {
			cap = newDeferredCaptureAttempt(budget)

			sink := &benchCaptureSink{}
			if path == "slow" {
				sink.delay = 20 * time.Millisecond
			}
			cap.setTarget(sink, nil)
			defer cap.Wait()
			_ = cap.AppendRequestBody(data)
		}
		url := server.URL + "/" + path
		var reader io.Reader
		if mode == "fast" {
			var req fasthttp.Request
			var resp fasthttp.Response
			req.SetRequestURI(url)
			req.Header.SetMethod("POST")
			req.SetBody(data)
			resp.StreamBody = true
			bc, stop := schemas.NewBifrostContextWithCancel(ctx)
			defer stop()
			if err := utils.DoStreamingRequest(bc, fast, &req, &resp); err != nil {
				return err
			}
			defer func() { _ = resp.CloseBodyStream() }()
			reader = resp.BodyStream()
			if reader != nil {
				defer utils.SetupStreamCancellation(bc, reader, nil)()
			}
			if reader == nil {
				reader = bytes.NewReader(resp.Body())
			}
		} else {
			req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(data))
			if err != nil {
				return err
			}
			resp, err := client.Do(req)
			if err != nil {
				return err
			}
			defer func() { _ = resp.Body.Close() }()
			reader = resp.Body
		}
		out.header = time.Since(start)
		scan := bufio.NewScanner(reader)
		var prev time.Duration
		for scan.Scan() {
			line := scan.Bytes()
			if len(line) == 0 {
				continue
			}
			now := time.Since(start)
			if cap != nil {
				_ = cap.AppendResponseBody(line)
			}
			if out.event == 0 {
				out.event = now
			}
			if bytes.Contains(line, []byte(`"content"`)) {
				if out.token == 0 {
					out.token = now
				} else {
					out.gaps = append(out.gaps, now-prev)
				}
				prev = now
			}
		}
		if err := scan.Err(); err != nil {
			return err
		}
		if out.token == 0 {
			return fmt.Errorf("missing token")
		}
		return nil
	}
	stats := func() string {
		fds, _ := os.ReadDir("/proc/self/fd")
		rss := "n/a"
		status, _ := os.ReadFile("/proc/self/status")
		for line := range strings.SplitSeq(string(status), "\n") {
			if strings.HasPrefix(line, "VmRSS:") {
				rss = strings.TrimSpace(line[6:])
			}
		}
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		s := []metrics.Sample{{Name: "/cpu/classes/gc/total:cpu-seconds"}}
		metrics.Read(s)
		return fmt.Sprintf("go=%d fd=%d active=%d heap=%d allocated=%d rss=%s gcCPU=%.4fs", runtime.NumGoroutine(), len(fds), active.Load(), m.HeapAlloc, m.TotalAlloc, rss, s[0].Value.Float64())
	}
	t.Log("before", stats())
	for _, path := range []string{"cold", "warm", "long", "think", "large", "capture", "slow", "full", "headers", "first", "cancel", "tls"} {
		if n < 50 && path == "long" {
			continue
		}
		var release func()
		if path == "full" {
			if !budget.TryAcquire(64 << 20) {
				t.Fatal("reserve")
			}
			release = func() { budget.Release(64 << 20) }
		}
		stallTLS.Store(path == "tls")
		canceled := path == "headers" || path == "first" || path == "cancel" || path == "tls"
		if path == "cancel" {
			path = "long"
		}
		base, proto := accepted.Load(), h2.Load()
		previousReuse, previousTLS := reused.Load(), handshakes.Load()
		peak.Store(0)
		samples := make([]sample, n)
		ctx, cancel := context.WithTimeout(t.Context(), d+15*time.Second)
		var wg sync.WaitGroup
		for i := range samples {
			wg.Go(func() {
				err := do(ctx, path, &samples[i])
				if !canceled && err != nil {
					t.Error(err)
				}
			})
		}
		var stop time.Time
		if canceled {
			time.Sleep(100 * time.Millisecond)
			stop = time.Now()
			cancel()
		}
		wg.Wait()
		cancel()
		if release != nil {
			release()
		}
		if budget.Pending() != 0 {
			t.Fatal("capture budget leaked")
		}
		if canceled {
			t.Logf("cancel-%s before closing idle: %s", path, stats())
			closeIdle()
			for open.Load() > 0 && time.Since(stop) < 3*time.Second {
				closeIdle()
				time.Sleep(time.Millisecond)
			}
			t.Logf("cancel-%s release=%v sockets=%d %s", path, time.Since(stop), open.Load(), stats())
			if active.Load() != 0 || open.Load() != 0 {
				t.Error("open connections after cancel and idle cleanup")
			}
			continue
		}
		var head, event, token, gaps []time.Duration
		for _, s := range samples {
			head = append(head, s.header)
			event = append(event, s.event)
			token = append(token, s.token)
			gaps = append(gaps, s.gaps...)
		}
		pct := func(v []time.Duration) string {
			if len(v) == 0 {
				return "-"
			}
			slices.Sort(v)
			return fmt.Sprintf("%v/%v/%v", v[(len(v)*50-1)/100], v[(len(v)*95-1)/100], v[(len(v)*99-1)/100])
		}
		fresh := accepted.Load() - base
		streams := h2.Load() - proto
		if (mode == "h2" && streams != int64(n)) || (mode != "h2" && streams != 0) {
			t.Fatal("unexpected protocol")
		}
		t.Logf("%s n=%d headers=%s event=%s TTFT=%s gap=%s newTCP=%d TLS=%d reuse=%.1f%% H2=%d peak=%d %s", path, n, pct(head), pct(event), pct(token), pct(gaps), fresh, handshakes.Load()-previousTLS, 100*float64(reused.Load()-previousReuse)/float64(n), streams, peak.Load(), stats())
	}
	// Saturate H1 connections or H2 stream slots, then cancel a queued caller.
	stallTLS.Store(false)
	if mode == "h2" {
		tr = tr.Clone()
		tr.MaxConnsPerHost = 1
		tr.HTTP2 = &http.HTTP2Config{StrictMaxConcurrentRequests: true}
		client = &http.Client{Transport: tr}
	}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	var holders sync.WaitGroup
	for range n {
		holders.Go(func() {
			if err := do(ctx, "hold", new(sample)); err != nil {
				t.Error(err)
			}
		})
	}
	for range n {
		select {
		case <-poolReady:
		case <-ctx.Done():
			t.Fatal("pool did not saturate")
		}
	}
	wait, stop := context.WithCancel(ctx)
	result := make(chan error, 1)
	go func() { result <- do(wait, "waiting", new(sample)) }()
	time.Sleep(50 * time.Millisecond)
	start := time.Now()
	stop()
	if err := <-result; err == nil || waitingHits.Load() != 0 {
		t.Error("queued request escaped pool")
	}
	t.Logf("pool cancel return=%v %s", time.Since(start), stats())
	close(poolRelease)
	holders.Wait()
	closeIdle()
	for open.Load() > 0 && time.Since(start) < 3*time.Second {
		closeIdle()
		time.Sleep(time.Millisecond)
	}
	t.Logf("pool cleanup sockets=%d %s", open.Load(), stats())
	if open.Load() != 0 || waitingHits.Load() != 0 {
		t.Error("pool did not drain cleanly")
	}
}
