package utils

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"testing"
	"time"

	"github.com/valyala/fasthttp"
)

func TestAttempt3_DialIsolationAndTimeout(t *testing.T) {
	started := make(chan struct{}, 128)
	release := make(chan struct{})
	client := &fasthttp.Client{Dial: func(string) (net.Conn, error) {
		started <- struct{}{}
		<-release
		return nil, errors.New("released")
	}}
	ConfigureDialer(client, true)
	defer close(release)
	for range 128 {
		go func() { _, _ = client.DialTimeout("example.com:80", 2*time.Second) }()
	}
	for range 128 {
		select {
		case <-started:
		case <-time.After(3 * time.Second):
			t.Fatal("callbacks did not start")
		}
	}
	_, err := client.DialTimeout("example.com:80", 20*time.Millisecond)
	if !errors.Is(err, fasthttp.ErrTimeout) {
		t.Errorf("saturated callback error = %v, want ErrTimeout", err)
	}
	direct := &fasthttp.Client{}
	configureDialer(direct, true, func(context.Context, string, string) ([]net.IP, error) {
		return nil, errors.New("direct resolver reached")
	}, func(*net.Dialer, string, string) (net.Conn, error) { return nil, errors.New("unexpected dial") })
	_, err = direct.DialTimeout("example.com:80", 50*time.Millisecond)
	if err == nil || err.Error() != "direct resolver reached" {
		t.Errorf("direct blocked by unrelated client: %v", err)
	}
	other := &fasthttp.Client{Dial: func(string) (net.Conn, error) { return nil, errors.New("other callback reached") }}
	ConfigureDialer(other, true)
	_, err = other.DialTimeout("example.com:80", 50*time.Millisecond)
	if err == nil || err.Error() != "other callback reached" {
		t.Errorf("unrelated client blocked: %v", err)
	}
}

func TestAttempt3_NetHTTPConnectBudget(t *testing.T) {
	for _, parent := range []time.Duration{0, 200 * time.Millisecond} {
		t.Run(parent.String(), func(t *testing.T) {
			transport := &http.Transport{}
			var lookupDeadline, dialDeadline time.Time
			configureNetHTTPDialer(transport, true, func(ctx context.Context, _, _ string) ([]net.IP, error) {
				lookupDeadline, _ = ctx.Deadline()
				return []net.IP{net.ParseIP("127.0.0.1")}, nil
			}, func(ctx context.Context, _, _ string) (net.Conn, error) {
				dialDeadline, _ = ctx.Deadline()
				return nil, errors.New("done")
			})
			ctx := context.Background()
			cancel := func() {}
			if parent > 0 {
				ctx, cancel = context.WithTimeout(ctx, parent)
			}
			defer cancel()
			before := time.Now()
			_, _ = transport.DialContext(ctx, "tcp", "example.com:443")
			if lookupDeadline.IsZero() || !lookupDeadline.Equal(dialDeadline) || lookupDeadline.Sub(before) > 10*time.Second+20*time.Millisecond || (parent > 0 && lookupDeadline.Sub(before) > parent+20*time.Millisecond) {
				t.Fatalf("lookup deadline %v dial deadline %v start %v parent %v", lookupDeadline, dialDeadline, before, parent)
			}
		})
	}
}

func TestAttempt3_ProxyHandshakeDefaultBudget(t *testing.T) {
	if proxyHandshakeTimeout > connectBudget {
		t.Fatalf("proxy handshake budget = %v, want <= %v", proxyHandshakeTimeout, connectBudget)
	}
}

func TestAttempt3_ProxyHandshakeClosesUnderlyingSocket(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	closed := make(chan error, 1)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			closed <- err
			return
		}
		defer conn.Close()
		_, err = io.Copy(io.Discard, conn)
		closed <- err
	}()
	previous := proxyHandshakeTimeout
	proxyHandshakeTimeout = 80 * time.Millisecond
	defer func() { proxyHandshakeTimeout = previous }()
	_, err = proxyDialFunc("http://"+ln.Addr().String(), "http", nil)("example.com:443")
	if err == nil {
		t.Fatal("stalled CONNECT succeeded")
	}
	select {
	case err := <-closed:
		if err != nil {
			t.Fatalf("proxy read: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("proxy socket did not close")
	}
}

func TestAttempt3_NetHTTPParentCancellationStopsLookup(t *testing.T) {
	transport := &http.Transport{}
	started := make(chan struct{})
	stopped := make(chan struct{})
	configureNetHTTPDialer(transport, true, func(ctx context.Context, _, _ string) ([]net.IP, error) {
		close(started)
		<-ctx.Done()
		close(stopped)
		return nil, ctx.Err()
	}, func(context.Context, string, string) (net.Conn, error) { return nil, errors.New("unexpected dial") })
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { _, err := transport.DialContext(ctx, "tcp", "example.com:443"); done <- err }()
	<-started
	cancel()
	select {
	case <-stopped:
	case <-time.After(time.Second):
		t.Fatal("lookup still active")
	}
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want canceled", err)
	}
}

func TestAttempt3_CallbackTimeoutClassification(t *testing.T) {
	client := &fasthttp.Client{Dial: func(string) (net.Conn, error) { return nil, context.DeadlineExceeded }}
	ConfigureDialer(client, true)
	_, err := client.DialTimeout("example.com:80", time.Second)
	if !errors.Is(err, fasthttp.ErrTimeout) {
		t.Fatalf("got %v, want fasthttp.ErrTimeout", err)
	}
}
