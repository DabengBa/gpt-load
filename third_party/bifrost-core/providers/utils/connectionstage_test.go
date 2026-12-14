package utils

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/valyala/fasthttp"
)

// TestConfigureDialer_BoundsConnectStage pins that provider clients install a
// DialTimeout callback with an initial DNS+TCP budget, even when the client's
// request timeout is enormous. fasthttp ignores Dial when DialTimeout is set,
// so the callback is the only place where a connect budget can be applied.
func TestConfigureDialer_BoundsConnectStage(t *testing.T) {
	client := &fasthttp.Client{ReadTimeout: 24 * time.Hour, WriteTimeout: 24 * time.Hour}
	var gotTimeout time.Duration
	configureDialer(client, true,
		func(context.Context, string, string) ([]net.IP, error) {
			return []net.IP{net.ParseIP("127.0.0.1")}, nil
		},
		func(d *net.Dialer, _, _ string) (net.Conn, error) {
			gotTimeout = time.Until(d.Deadline)
			return nil, errors.New("stop after recording budget")
		},
	)
	if client.DialTimeout == nil {
		t.Fatal("ConfigureDialer did not install a DialTimeout callback")
	}
	_, _ = client.DialTimeout("example.com:443", 0)
	if gotTimeout <= 0 || gotTimeout > 10*time.Second {
		t.Fatalf("DNS+TCP budget = %v, want within (0, 10s]", gotTimeout)
	}
}

func TestConfigureDialer_DNSAndTCPShareDeadline(t *testing.T) {
	client := &fasthttp.Client{}
	var remaining time.Duration
	configureDialer(client, true, func(ctx context.Context, _, _ string) ([]net.IP, error) {
		select {
		case <-time.After(100 * time.Millisecond):
			return []net.IP{net.ParseIP("127.0.0.1")}, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}, func(d *net.Dialer, _, _ string) (net.Conn, error) {
		remaining = time.Until(d.Deadline)
		return nil, errors.New("stop")
	})
	_, _ = client.DialTimeout("example.com:443", 250*time.Millisecond)
	if remaining <= 0 || remaining > 200*time.Millisecond {
		t.Fatalf("TCP remaining budget = %v, want DNS time deducted", remaining)
	}
}

// TestConfigureDialer_DialTimeoutBoundsExistingDial pins that a proxy/custom
// dialer configured before ConfigureDialer cannot keep a request waiting past
// the connect budget, and that a connection arriving late is closed rather
// than leaked.
func TestConfigureDialer_DialTimeoutBoundsExistingDial(t *testing.T) {
	lateConn := make(chan net.Conn, 1)
	client := &fasthttp.Client{ReadTimeout: 24 * time.Hour}
	client.Dial = func(string) (net.Conn, error) {
		clientConn, server := net.Pipe()
		lateConn <- server
		time.Sleep(300 * time.Millisecond)
		return clientConn, nil
	}
	ConfigureDialer(client, true)

	start := time.Now()
	_, err := client.DialTimeout("example.com:443", 50*time.Millisecond)
	if err == nil {
		t.Fatal("expected the slow existing dial to be cut off by the connect budget")
	}
	if elapsed := time.Since(start); elapsed > 200*time.Millisecond {
		t.Fatalf("slow dial blocked for %v, want bounded by the 50ms budget", elapsed)
	}
	select {
	case server := <-lateConn:
		server.SetReadDeadline(time.Now().Add(time.Second))
		buf := make([]byte, 1)
		if _, readErr := server.Read(buf); readErr == nil {
			t.Fatal("late-dial connection was not closed")
		}
	case <-time.After(time.Second):
		t.Fatal("existing dial never completed")
	}
}

func TestConfigureDialer_BoundsTLSHandshake(t *testing.T) {
	client := &fasthttp.Client{ReadTimeout: 24 * time.Hour, WriteTimeout: 24 * time.Hour}
	ConfigureDialer(client, true)
	if client.WriteTimeout != 24*time.Hour {
		t.Fatalf("WriteTimeout = %v, want original request write timeout", client.WriteTimeout)
	}
}

func TestConnectionStage_TLSStallParentDeadline(t *testing.T) {
	testTLSStall(t, 150*time.Millisecond, time.Second)
}

func TestConnectionStage_TLSStallDefaultBudget(t *testing.T) {
	testTLSStall(t, 0, 12*time.Second)
}

func testTLSStall(t *testing.T, parent, maximum time.Duration) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	closed := make(chan error, 1)
	go func() {
		conn, e := ln.Accept()
		if e != nil {
			closed <- e
			return
		}
		defer conn.Close()
		_, e = io.Copy(io.Discard, conn)
		closed <- e
	}()
	client := ConfigureDialer(&fasthttp.Client{WriteTimeout: 24 * time.Hour}, true)
	req, resp := fasthttp.AcquireRequest(), fasthttp.AcquireResponse()
	defer fasthttp.ReleaseRequest(req)
	defer fasthttp.ReleaseResponse(resp)
	req.SetRequestURI("https://" + ln.Addr().String())
	ctx := context.Background()
	cancel := func() {}
	if parent > 0 {
		ctx, cancel = context.WithTimeout(ctx, parent)
	}
	defer cancel()
	unbind := bindRequestContext(req, ctx)
	defer unbind()
	start := time.Now()
	err = client.Do(req, resp)
	if err == nil || time.Since(start) > maximum || (parent == 0 && time.Since(start) < 9*time.Second) {
		t.Fatalf("handshake err=%v elapsed=%v", err, time.Since(start))
	}
	select {
	case <-closed:
	case <-time.After(time.Second):
		t.Fatal("stalled TLS socket remains open")
	}
}

// TestContextTransport_PoolWaitHonorsCancellation pins that a request waiting
// for a pooled connection observes its context: cancelling must unblock the
// caller and terminate the underlying wait, not just stop the outer call.
func TestContextTransport_PoolWaitHonorsCancellation(t *testing.T) {
	t.Run("deadline", func(t *testing.T) { testPoolWait(t, false) })
	t.Run("manual", func(t *testing.T) { testPoolWait(t, true) })
}

func TestContextTransport_StreamSlotHeldUntilClose(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer server.Close()
	client := ConfigureDialer(&fasthttp.Client{
		MaxConnsPerHost: 1, MaxConnWaitTimeout: 100 * time.Millisecond, StreamResponseBody: true,
	}, true)
	var req fasthttp.Request
	var first, next fasthttp.Response
	req.SetRequestURI(server.URL)
	if err := client.Do(&req, &first); err != nil {
		t.Fatal(err)
	}
	defer first.CloseBodyStream()
	ctx, cancel := context.WithCancel(context.Background())
	unbind := bindRequestContext(&req, ctx)
	timer := time.AfterFunc(20*time.Millisecond, cancel)
	err := client.Do(&req, &next)
	timer.Stop()
	cancel()
	unbind()
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("waiting behind live stream: %v", err)
	}
	if err := client.Do(&req, &next); !errors.Is(err, fasthttp.ErrNoFreeConns) {
		t.Fatalf("occupied stream slot: %v", err)
	}
	if err := first.CloseBodyStream(); err != nil {
		t.Fatal(err)
	}
	if err := client.Do(&req, &next); err != nil {
		t.Fatalf("slot not released: %v", err)
	}
	_ = next.CloseBodyStream()
}

func testPoolWait(t *testing.T, manual bool) {
	hold := make(chan struct{})
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/hold") {
			select {
			case <-hold:
			default:
				close(hold)
			}
			<-release
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()
	released := make(chan struct{})
	defer func() {
		select {
		case <-released:
		default:
			close(release)
		}
	}()

	client := &fasthttp.Client{
		MaxConnsPerHost:    1,
		MaxConnWaitTimeout: 30 * time.Second,
		ReadTimeout:        10 * time.Second,
		WriteTimeout:       10 * time.Second,
	}
	ConfigureDialer(client, true)

	firstReq := fasthttp.AcquireRequest()
	firstResp := fasthttp.AcquireResponse()
	defer fasthttp.ReleaseRequest(firstReq)
	defer fasthttp.ReleaseResponse(firstResp)
	firstReq.SetRequestURI(server.URL + "/hold")
	firstDone := make(chan error, 1)
	go func() { firstDone <- client.Do(firstReq, firstResp) }()
	select {
	case <-hold:
	case <-time.After(3 * time.Second):
		t.Fatal("first request did not reach the server")
	}

	var ctx context.Context
	var cancel context.CancelFunc
	if manual {
		ctx, cancel = context.WithCancel(context.Background())
	} else {
		ctx, cancel = context.WithTimeout(context.Background(), 200*time.Millisecond)
	}
	defer cancel()
	secondReq := fasthttp.AcquireRequest()
	secondResp := fasthttp.AcquireResponse()
	defer fasthttp.ReleaseRequest(secondReq)
	defer fasthttp.ReleaseResponse(secondResp)
	secondReq.SetRequestURI(server.URL + "/second")
	unbind := bindRequestContext(secondReq, ctx)
	defer unbind()
	secondDone := make(chan error, 1)
	go func() {
		secondDone <- client.Do(secondReq, secondResp)
	}()
	if manual {
		time.Sleep(30 * time.Millisecond)
		cancel()
	}
	select {
	case err := <-secondDone:
		if manual {
			if !errors.Is(err, context.Canceled) {
				t.Errorf("manual cancellation: %v", err)
			}
		} else if !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, fasthttp.ErrTimeout) {
			t.Fatalf("pool-wait deadline error = %v, want deadline/timeout", err)
		}
	case <-time.After(2 * time.Second):
		t.Error("parent cancellation did not unblock the pooled-connection wait")
		close(released)
		close(release)
		<-secondDone
	}

	select {
	case <-released:
	default:
		close(released)
		close(release)
	}
	select {
	case <-firstDone:
	case <-time.After(3 * time.Second):
		t.Fatal("first request did not finish after the server released it")
	}
}
