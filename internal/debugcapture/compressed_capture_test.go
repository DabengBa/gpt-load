//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"bytes"
	"compress/gzip"
	"strings"
	"testing"
	"time"
)

func TestCaptureCompressedRequestRedaction(t *testing.T) {
	now := time.Now()
	store := newTestStore(t, &now)
	session, err := store.StartSession(SessionMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	attempt, err := session.StartAttempt(AttemptMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	if err = attempt.AppendHeaders(DirectionRequest, []byte("Content-Encoding: gzip\r\n")); err != nil {
		t.Fatal(err)
	}
	var encoded bytes.Buffer
	w := gzip.NewWriter(&encoded)
	_, _ = w.Write([]byte(`{"api_key":"compressed-secret","input":"ordinary"}`))
	_ = w.Close()
	data := encoded.Bytes()
	for _, part := range [][]byte{data[:len(data)/2], data[len(data)/2:]} {
		if err = attempt.AppendBodyPart(DirectionRequest, bytes.NewReader(part)); err != nil {
			t.Fatal(err)
		}
	}
	if err = attempt.Complete(); err != nil {
		t.Fatal(err)
	}
	got, err := store.ReadPart(session.ID(), attempt.ID(), PartBody, DirectionRequest)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(got), "compressed-secret") || !strings.Contains(string(got), `"api_key":"[REDACTED]"`) {
		t.Fatalf("captured body = %q", got)
	}
}
