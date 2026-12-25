//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"testing"
	"time"

	"gorm.io/gorm"
	"gpt-load/internal/platform/capturebudget"
	"gpt-load/internal/storage/models"
)

type blockedReader struct {
	started chan struct{}
	release chan struct{}
}

func (r *blockedReader) Read([]byte) (int, error) {
	close(r.started)
	<-r.release
	return 0, io.EOF
}

func TestAppendReaderDoesNotHoldDatabaseWriter(t *testing.T) {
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
	r := &blockedReader{started: make(chan struct{}), release: make(chan struct{})}
	appendDone := make(chan error, 1)
	go func() { appendDone <- attempt.AppendBodyPart(DirectionRequest, r) }()
	<-r.started
	writeDone := make(chan error, 1)
	go func() { _, err := store.StartSession(SessionMetadata{}); writeDone <- err }()
	select {
	case err := <-writeDone:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(time.Second):
		t.Error("reader held the database writer while blocked")
		close(r.release)
		if err := <-appendDone; err != nil {
			t.Error(err)
		}
		if err := <-writeDone; err != nil {
			t.Error(err)
		}
		return
	}
	close(r.release)
	if err := <-appendDone; err != nil {
		t.Error(err)
	}
}

type failingReader struct{ err error }

func (r failingReader) Read(p []byte) (int, error) {
	return copy(p, "partial"), r.err
}

func TestAppendReadFailureCannotCompleteAttempt(t *testing.T) {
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
	want := errors.New("reader interrupted")
	if err := attempt.AppendBodyPart(DirectionResponse, failingReader{want}); !errors.Is(err, want) {
		t.Fatalf("AppendBodyPart() = %v, want %v", err, want)
	}
	if err := attempt.Complete(); !errors.Is(err, want) {
		t.Fatalf("Complete() = %v, want %v", err, want)
	}
}

func TestAppendBudgetIsReleasedAndRejectionPreventsCompletion(t *testing.T) {
	now := time.Now()
	store := newTestStore(t, &now)
	budget := capturebudget.New(bodyChunkSize + 4)
	store.SetCaptureBudget(budget)
	session, err := store.StartSession(SessionMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	attempt, err := session.StartAttempt(AttemptMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	if err := attempt.AppendBodyPart(DirectionRequest, io.LimitReader(zeroReader{}, 10)); !errors.Is(err, errCaptureBudget) {
		t.Fatalf("AppendBodyPart() = %v, want budget error", err)
	}
	if got := budget.Pending(); got != 0 {
		t.Fatalf("pending = %d, want 0", got)
	}
	if err := attempt.Complete(); !errors.Is(err, errCaptureBudget) {
		t.Fatalf("Complete() = %v, want budget error", err)
	}
}

type zeroReader struct{}

func (zeroReader) Read(p []byte) (int, error) { clear(p); return len(p), nil }

func TestAppendReturnsDatabaseErrorSynchronously(t *testing.T) {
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
	if err := store.db.Exec(`CREATE TRIGGER deny_chunk BEFORE INSERT ON debug_capture_chunks BEGIN SELECT RAISE(ABORT, 'denied'); END`).Error; err != nil {
		t.Fatal(err)
	}
	if err := attempt.AppendBodyPart(DirectionRequest, io.LimitReader(zeroReader{}, 1)); err == nil {
		t.Fatal("AppendBodyPart returned success for a rejected database write")
	}
}

func TestBufferedAttemptCombinesOperationsAndFlushes(t *testing.T) {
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
	var inserts, updates int
	if err := store.db.Callback().Create().After("gorm:create").Register("test:batch-inserts", func(tx *gorm.DB) {
		if tx.Statement.Table == "debug_capture_chunks" {
			inserts++
		}
	}); err != nil {
		t.Fatal(err)
	}
	if err := store.db.Callback().Update().After("gorm:update").Register("test:batch-updates", func(tx *gorm.DB) {
		if tx.Statement.Table == "debug_capture_attempts" {
			updates++
		}
	}); err != nil {
		t.Fatal(err)
	}
	if err := batch.AppendBody(DirectionRequest, []byte("one")); err != nil {
		t.Fatal(err)
	}
	if err := batch.AppendBody(DirectionRequest, []byte("two")); err != nil {
		t.Fatal(err)
	}
	if err := batch.RecordEvent(EventRecord{Kind: "one"}); err != nil {
		t.Fatal(err)
	}
	if err := batch.RecordEvent(EventRecord{Kind: "two"}); err != nil {
		t.Fatal(err)
	}
	if budget.Pending() == 0 {
		t.Fatal("buffered work was not charged")
	}
	if err := store.Flush(); err != nil {
		t.Fatal(err)
	}
	if budget.Pending() != 0 {
		t.Fatalf("budget after flush = %d", budget.Pending())
	}
	if inserts != 1 || updates != 1 {
		t.Fatalf("chunk inserts=%d metadata updates=%d, want one each", inserts, updates)
	}
	got, err := store.ReadPart(session.ID(), attempt.ID(), PartBody, DirectionRequest)
	if err != nil || string(got) != "onetwo" {
		t.Fatalf("ReadPart = %q, %v", got, err)
	}
	record, err := store.ReadSession(session.ID())
	if err != nil || len(record.Attempts) != 1 || len(record.Attempts[0].Metadata.Events) != 2 {
		t.Fatalf("events = %#v, %v", record.Attempts, err)
	}
	if err := batch.Complete(); err != nil {
		t.Fatal(err)
	}
}

func TestBufferedAttemptTimerAndFailedCompletion(t *testing.T) {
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
	if err := batch.AppendBody(DirectionResponse, []byte("timer")); err != nil {
		t.Fatal(err)
	}
	deadline := time.After(time.Second)
	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()
	for {
		var count int64
		if err := store.db.Model(&models.DebugCaptureChunk{}).Where("attempt_id = ?", attempt.ID()).Count(&count).Error; err != nil {
			t.Fatal(err)
		}
		if count == 1 {
			break
		}
		select {
		case <-deadline:
			t.Fatal("timer did not flush")
		case <-ticker.C:
		}
	}
	if err := store.db.Exec(`CREATE TRIGGER deny_buffered_chunk BEFORE INSERT ON debug_capture_chunks BEGIN SELECT RAISE(ABORT, 'denied'); END`).Error; err != nil {
		t.Fatal(err)
	}
	if err := batch.AppendBody(DirectionResponse, []byte("bad")); err != nil {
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
}

func TestSynchronousMetadataBudget(t *testing.T) {
	now := time.Now()
	store := newTestStore(t, &now)
	limited := capturebudget.New(1)
	store.SetCaptureBudget(limited)
	if _, err := store.StartSession(SessionMetadata{RequestID: "too large"}); !errors.Is(err, errCaptureBudget) {
		t.Fatalf("StartSession() = %v, want budget error", err)
	}
	if got := limited.Pending(); got != 0 {
		t.Fatalf("rejected session pending = %d", got)
	}
	budget := capturebudget.New(1 << 20)
	store.SetCaptureBudget(budget)
	var charged int
	observe := func(tx *gorm.DB) {
		if (tx.Statement.Table == "debug_captures" || tx.Statement.Table == "debug_capture_attempts") && budget.Pending() > 0 {
			charged++
		}
	}
	if err := store.db.Callback().Create().Before("gorm:create").Register("test:metadata-create-budget", observe); err != nil {
		t.Fatal(err)
	}
	if err := store.db.Callback().Update().Before("gorm:update").Register("test:metadata-update-budget", observe); err != nil {
		t.Fatal(err)
	}
	session, err := store.StartSession(SessionMetadata{RequestID: "start"})
	if err != nil {
		t.Fatal(err)
	}
	attempt, err := session.StartAttempt(AttemptMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	if err := session.UpdateMetadata(SessionMetadata{Protocol: "test"}); err != nil {
		t.Fatal(err)
	}
	if err := attempt.RecordResponseFlush(); err != nil {
		t.Fatal(err)
	}
	if charged != 4 {
		t.Fatalf("charged metadata writes = %d, want 4", charged)
	}
	if got := budget.Pending(); got != 0 {
		t.Fatalf("successful writes pending = %d", got)
	}
	store.SetCaptureBudget(limited)
	if _, err := session.StartAttempt(AttemptMetadata{}); !errors.Is(err, errCaptureBudget) {
		t.Fatalf("StartAttempt() = %v, want budget error", err)
	}
	if err := session.UpdateMetadata(SessionMetadata{Protocol: "no"}); !errors.Is(err, errCaptureBudget) {
		t.Fatalf("UpdateMetadata() = %v, want budget error", err)
	}
	if err := attempt.RecordResponseFlush(); !errors.Is(err, errCaptureBudget) {
		t.Fatalf("RecordResponseFlush() = %v, want budget error", err)
	}
	if got := limited.Pending(); got != 0 {
		t.Fatalf("rejected writes pending = %d", got)
	}
	store.SetCaptureBudget(budget)
	if err := store.db.Exec(`CREATE TRIGGER deny_metadata_budget BEFORE UPDATE ON debug_captures BEGIN SELECT RAISE(ABORT, 'denied'); END`).Error; err != nil {
		t.Fatal(err)
	}
	if err := session.UpdateMetadata(SessionMetadata{Protocol: "denied"}); err == nil {
		t.Fatal("expected database error")
	}
	if got := budget.Pending(); got != 0 {
		t.Fatalf("failed write pending = %d", got)
	}
}

func TestCommittedReadsAndSessionCompletionIgnoreOtherBatchFailure(t *testing.T) {
	now := time.Now()
	store := newTestStore(t, &now)
	good, err := store.StartSession(SessionMetadata{RequestID: "good"})
	if err != nil {
		t.Fatal(err)
	}
	goodAttempt, err := good.StartAttempt(AttemptMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	if err := goodAttempt.AppendBodyPart(DirectionRequest, bytes.NewReader([]byte("committed"))); err != nil {
		t.Fatal(err)
	}
	goodBatch := goodAttempt.Buffered()
	if err := goodBatch.AppendBody(DirectionRequest, []byte("-pending")); err != nil {
		t.Fatal(err)
	}
	goodBatch.mu.Lock()
	goodBatch.timer.Stop()
	goodBatch.mu.Unlock()
	bad, err := store.StartSession(SessionMetadata{RequestID: "bad"})
	if err != nil {
		t.Fatal(err)
	}
	badAttempt, err := bad.StartAttempt(AttemptMetadata{})
	if err != nil {
		t.Fatal(err)
	}
	badBatch := badAttempt.Buffered()
	trigger := fmt.Sprintf(`CREATE TRIGGER deny_other_batch BEFORE INSERT ON debug_capture_chunks WHEN NEW.capture_id = '%s' BEGIN SELECT RAISE(ABORT, 'other batch failed'); END`, bad.ID())
	if err := store.db.Exec(trigger).Error; err != nil {
		t.Fatal(err)
	}
	if err := badBatch.AppendBody(DirectionRequest, []byte("bad")); err != nil {
		t.Fatal(err)
	}
	if err := badBatch.Flush(); err == nil {
		t.Fatal("expected bad batch failure")
	}
	if _, err := store.QuerySessions(SessionQuery{RequestID: "good", Limit: 10}); err != nil {
		t.Errorf("QuerySessions: %v", err)
	}
	if _, err := store.ReadSession(good.ID()); err != nil {
		t.Errorf("ReadSession: %v", err)
	}
	got, err := store.ReadPart(good.ID(), goodAttempt.ID(), PartBody, DirectionRequest)
	if err != nil || string(got) != "committed" {
		t.Errorf("ReadPart = %q, %v; want committed snapshot", got, err)
	}
	var archive bytes.Buffer
	if err := store.ExportZIP(good.ID(), &archive); err != nil {
		t.Errorf("ExportZIP: %v", err)
	}
	if err := good.Complete(); err != nil {
		t.Fatalf("good Complete: %v", err)
	}
	got, err = store.ReadPart(good.ID(), goodAttempt.ID(), PartBody, DirectionRequest)
	if err != nil || string(got) != "committed-pending" {
		t.Errorf("after Complete ReadPart = %q, %v", got, err)
	}
	if err := bad.Complete(); err == nil {
		t.Error("bad Complete succeeded after its own batch failure")
	}
	_ = badBatch.Fail(errors.New("cleanup"))
}
