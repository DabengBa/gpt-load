//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"bytes"
	"compress/gzip"
	"strings"
	"testing"
	"time"

	"gpt-load/internal/platform/capturebudget"
	"gpt-load/internal/storage/models"
)

func TestBufferedAttemptRedactsHeadersAndJSONBodies(t *testing.T) {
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
	batch := attempt.Buffered()
	if err := batch.AppendHeaders(DirectionRequest, []byte("Authorization: Bearer secret-token\r\nX-Normal: ordinary\r\n")); err != nil {
		t.Fatal(err)
	}
	// JSON split across observer callbacks must not reach the database
	// unredacted in an earlier chunk.
	if err := batch.AppendBody(DirectionRequest, []byte(`{"api_key":"body-secret","input":"kept"}`)); err != nil {
		t.Fatal(err)
	}
	if err := batch.Flush(); err != nil {
		t.Fatal(err)
	}
	var rows []models.DebugCaptureChunk
	if err := store.db.Find(&rows, "attempt_id = ?", attempt.ID()).Error; err != nil {
		t.Fatal(err)
	}
	for _, row := range rows {
		if strings.Contains(string(row.Data), "secret") {
			t.Fatalf("unredacted data persisted before completion: part=%s data=%q", row.Part, row.Data)
		}
	}
	if err := batch.Complete(); err != nil {
		t.Fatal(err)
	}
	headers, err := store.ReadPart(session.ID(), attempt.ID(), PartHeaders, DirectionRequest)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(headers), "secret-token") || !strings.Contains(string(headers), "Authorization: Bearer [REDACTED]") {
		t.Fatalf("headers = %q", headers)
	}
	body, err := store.ReadPart(session.ID(), attempt.ID(), PartBody, DirectionRequest)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(body), "body-secret") || !strings.Contains(string(body), `"api_key":"[REDACTED]"`) || !strings.Contains(string(body), `"input":"kept"`) {
		t.Fatalf("body = %q", body)
	}
}

func TestBufferedAttemptRedactsCompressedBodies(t *testing.T) {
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
	batch := attempt.Buffered()
	if err := batch.AppendHeaders(DirectionResponse, []byte("Content-Encoding: gzip\r\n")); err != nil {
		t.Fatal(err)
	}
	var encoded bytes.Buffer
	w := gzip.NewWriter(&encoded)
	_, _ = w.Write([]byte(`{"credential":"compressed-secret","input":"ordinary"}`))
	_ = w.Close()
	data := encoded.Bytes()
	if err := batch.AppendBody(DirectionResponse, data[:len(data)/2]); err != nil {
		t.Fatal(err)
	}
	if err := batch.AppendBody(DirectionResponse, data[len(data)/2:]); err != nil {
		t.Fatal(err)
	}
	if err := batch.Complete(); err != nil {
		t.Fatal(err)
	}
	got, err := store.ReadPart(session.ID(), attempt.ID(), PartBody, DirectionResponse)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(got), "compressed-secret") || !strings.Contains(string(got), `"credential":"[REDACTED]"`) || !strings.Contains(string(got), `"input":"ordinary"`) {
		t.Fatalf("captured body = %q", got)
	}
}

func TestBufferedRedactionPendingBudget(t *testing.T) {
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
	budget := capturebudget.New(32)
	store.SetCaptureBudget(budget)
	batch := attempt.Buffered()
	part := []byte(`{"api_key":"`)
	if err := batch.AppendBody(DirectionRequest, part); err != nil {
		t.Fatal(err)
	}
	if got := budget.Pending(); got != int64(len(part)) {
		t.Errorf("pending = %d", got)
	}
	if err := batch.AppendBody(DirectionRequest, make([]byte, 32)); err != errCaptureBudget {
		t.Errorf("overflow = %v", err)
	}
	if err := batch.Complete(); err == nil {
		t.Fatal("overflow marked complete")
	}
	if got := budget.Pending(); got != 0 {
		t.Errorf("leaked %d bytes", got)
	}
}

func TestBufferedAttemptFailurePreventsCompletionAfterRedaction(t *testing.T) {
	now := time.Now()
	store := newTestStore(t, &now)
	budget := capturebudget.New(1 << 20)
	store.SetCaptureBudget(budget)
	session, err := store.StartSession(SessionMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	attempt, err := session.StartAttempt(AttemptMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	batch := attempt.Buffered()
	if err := store.db.Exec(`CREATE TRIGGER deny_buffered_chunk BEFORE INSERT ON debug_capture_chunks BEGIN SELECT RAISE(ABORT, 'denied'); END`).Error; err != nil {
		t.Fatal(err)
	}
	if err := batch.AppendBody(DirectionRequest, []byte(`{"api_key":"secret"}`)); err != nil {
		t.Fatal(err)
	}
	if err := batch.Complete(); err == nil {
		t.Fatal("Complete accepted failed chunk write")
	}
	var row models.DebugCaptureAttempt
	if err := store.db.First(&row, "id = ?", attempt.ID()).Error; err != nil {
		t.Fatal(err)
	}
	if row.State == string(StateCompleted) {
		t.Fatal("attempt marked complete after failed batch")
	}
	if got := budget.Pending(); got != 0 {
		t.Fatalf("budget after failed flush = %d, want 0", got)
	}
}
