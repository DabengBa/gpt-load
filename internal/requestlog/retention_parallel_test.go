package requestlog

import (
	"context"
	"database/sql"
	"errors"
	"sync"
	"testing"
	"time"

	"gorm.io/gorm"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/platform/epochms"
	"gpt-load/internal/platform/redact"
	"gpt-load/internal/storage/models"
)

// Exercise the real worker and checkpoint while a heavy report holds a read
// transaction and retention has a second batch waiting behind queued writes.
func TestRetentionCleanupParallelUsageAndCheckpoint(t *testing.T) {
	db, _ := openRequestLogFileDB(t)
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	sqlDB.SetMaxOpenConns(2)
	key, rule := createCheckpointRule(t, db)
	runtime := accessquota.NewRuntime()
	if err := runtime.Reconcile(map[uint][]accessquota.Rule{key.ID: {{ID: rule.ID, Revision: 1, Kind: accessquota.KindPeriodic, LimitNanoUSD: 100, PeriodSeconds: 300}}}); err != nil {
		t.Fatal(err)
	}
	service := NewService(db, redact.New(), staticRetentionPolicy{days: 7}, runtime)
	now := time.Date(2026, 7, 24, 12, 0, 0, 0, time.UTC)
	rows := make([]models.RequestLog, 0, retentionBatchSize+1)
	for i := 0; i <= retentionBatchSize; i++ {
		rows = append(rows, retentionRow(i+1, now.Add(-8*24*time.Hour)))
	}
	if err := db.CreateInBatches(rows, 200).Error; err != nil {
		t.Fatal(err)
	}

	heavyStarted, heavyRelease := make(chan struct{}), make(chan struct{})
	if err := db.Callback().Query().Before("gorm:query").Register("test:parallel-heavy", func(tx *gorm.DB) {
		if tx.Statement.Table == "usage_stats" {
			select {
			case <-heavyStarted:
			default:
				close(heavyStarted)
				<-heavyRelease
			}
		}
	}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	heavyDone := make(chan error, 1)
	go func() {
		_, err := service.QueryUsage(ctx, UsageQuery{FromMS: 0, ToMS: 30 * epochms.MillisecondsPerDay, Granularity: UsageGranularityDay})
		heavyDone <- err
	}()
	t.Cleanup(func() {
		cancel()
		close(heavyRelease)
		if err := <-heavyDone; err != nil && !errors.Is(err, context.Canceled) {
			t.Error(err)
		}
	})
	select {
	case <-heavyStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("heavy query did not start")
	}

	// Occupy the only remaining connection to obtain an observable pool wait.
	conn, err := sqlDB.Conn(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := conn.Close(); err != nil && !errors.Is(err, sql.ErrConnDone) {
			t.Error(err)
		}
	}()
	before := sqlDB.Stats()
	deleted := make(chan struct{}, 1)
	if err := db.Callback().Delete().After("gorm:delete").Register("test:parallel-cleanup", func(tx *gorm.DB) {
		if tx.Statement.Table == "request_logs" {
			select {
			case deleted <- struct{}{}:
			default:
			}
		}
	}); err != nil {
		t.Fatal(err)
	}

	// The real worker is paused at its writer so a second emitted log forms a backlog.
	writerStarted, writerRelease := make(chan struct{}), make(chan struct{})
	var releaseWriter sync.Once
	checkpointWritten, checkpointRelease := make(chan struct{}), make(chan struct{})
	var releaseCheckpoint sync.Once
	originalCheckpoint := service.quotaWriter
	service.quotaWriter = accessQuotaCheckpointWriterFunc(func(ctx context.Context, snapshots []accessquota.RestoredState) error {
		err := originalCheckpoint.WriteSnapshots(ctx, snapshots)
		if err == nil {
			close(checkpointWritten)
			<-checkpointRelease
		}
		return err
	})
	originalWriter := service.writer
	service.writer = batchWriterFunc(func(ctx context.Context, rows []models.RequestLog) error {
		select {
		case <-writerStarted:
		default:
			close(writerStarted)
			<-writerRelease
		}
		return originalWriter.WriteBatch(ctx, rows)
	})
	timers := newManualTimerFactory()
	service.timerFactory = timers.New
	if err := service.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		releaseWriter.Do(func() { close(writerRelease) })
		releaseCheckpoint.Do(func() { close(checkpointRelease) })
		cancel()
		stopCtx, stopCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer stopCancel()
		_ = service.Stop(stopCtx)
	})
	service.Emit(testEvent("parallel-first"))
	receiveValue(t, timers.created).Fire()
	select {
	case <-writerStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("writer did not start")
	}
	service.Emit(testEvent("parallel-second"))
	ticket, decision := runtime.Admit(key.ID, time.Unix(100, 0))
	if !decision.Allowed {
		t.Fatalf("admit: %#v", decision)
	}
	runtime.Complete(ticket, 75)
	if s := service.Stats(); s.QueueDepth != 1 || s.AccessQuotaCheckpointDegraded {
		t.Fatalf("backlog stats: %#v", s)
	}

	sweepDone := make(chan struct{})
	go func() { defer close(sweepDone); service.Sweep(ctx, now) }()
	deadline := time.Now().Add(5 * time.Second)
	for sqlDB.Stats().WaitCount == before.WaitCount && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if sqlDB.Stats().WaitCount <= before.WaitCount {
		t.Fatal("cleanup did not wait for a connection")
	}
	if err := conn.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case <-deleted:
	case <-time.After(5 * time.Second):
		t.Fatal("first cleanup batch did not finish")
	}
	select {
	case <-sweepDone:
		t.Fatal("cleanup did not yield to the backlog")
	case <-time.After(30 * time.Millisecond):
	}
	waiting := sqlDB.Stats()
	t.Logf("connection wait: count %d -> %d, duration %s -> %s; backlog=%d", before.WaitCount, waiting.WaitCount, before.WaitDuration, waiting.WaitDuration, service.Stats().QueueDepth)
	if waiting.WaitDuration <= before.WaitDuration {
		t.Fatal("connection wait duration did not increase")
	}
	releaseWriter.Do(func() { close(writerRelease) })
	select {
	case <-checkpointWritten:
	case <-time.After(5 * time.Second):
		t.Fatal("checkpoint did not complete while cleanup yielded")
	}
	waitForCheckpointCost(t, db, rule.ID, 75)
	select {
	case <-sweepDone:
		t.Fatal("cleanup resumed while the write backlog remained")
	default:
	}
	if s := service.Stats(); s.QueueDepth != 1 {
		t.Fatalf("checkpoint completed without the expected backlog: %#v", s)
	}
	releaseCheckpoint.Do(func() { close(checkpointRelease) })
	deadline = time.Now().Add(5 * time.Second)
	for len(runtime.DirtySnapshots(1)) != 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if dirty := runtime.DirtySnapshots(1); len(dirty) != 0 {
		t.Fatalf("checkpoint remains dirty: %#v", dirty)
	}
	if s := service.Stats(); s.AccessQuotaCheckpointDegraded || s.AccessQuotaCheckpointWriteFailureTotal != 0 {
		t.Fatalf("checkpoint stats: %#v", s)
	}
	select {
	case <-sweepDone:
	case <-time.After(5 * time.Second):
		t.Fatal("cleanup did not resume")
	}
}
