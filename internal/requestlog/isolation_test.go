package requestlog

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"gorm.io/gorm"
	"gpt-load/internal/platform/epochms"
	"gpt-load/internal/storage/models"
)

func TestUsageHeavyIsolation(t *testing.T) {
	db := openRequestLogQueryDB(t)
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	sqlDB.SetMaxOpenConns(4)
	service := newRequestLogTestService(db)
	started := make(chan struct{}, 2)
	release := make(chan struct{})
	var count atomic.Int32
	if err := db.Callback().Query().Before("gorm:query").Register("test:usage-isolation", func(tx *gorm.DB) {
		if tx.Statement.Table == "usage_stats" && count.Add(1) == 1 {
			started <- struct{}{}
			<-release
		}
	}); err != nil {
		t.Fatal(err)
	}
	firstDone := make(chan struct{})
	t.Cleanup(func() { close(release); <-firstDone })
	heavy := UsageQuery{FromMS: 0, ToMS: 30 * epochms.MillisecondsPerDay, Granularity: UsageGranularityDay}
	go func() { defer close(firstDone); _, _ = service.QueryUsage(t.Context(), heavy) }()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("heavy query did not start")
	}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { _, err := service.QueryUsage(ctx, heavy); done <- err }()
	select {
	case <-time.After(100 * time.Millisecond):
	case err = <-done:
		cancel()
		t.Fatalf("second heavy query returned early: %v", err)
	}
	if count.Load() != 1 {
		cancel()
		t.Fatal("second heavy query reached database")
	}
	short := UsageQuery{FromMS: 0, ToMS: epochms.MillisecondsPerDay, Granularity: UsageGranularityDay}
	_, _ = service.QueryUsage(t.Context(), short)
	if count.Load() < 2 {
		cancel()
		t.Fatal("short usage query did not bypass heavy gate")
	}
	cancel()
	err = <-done
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled heavy query: %v", err)
	}

}

func TestRetentionCleanupDoesNotOverlap(t *testing.T) {
	db := openRequestLogQueryDB(t)
	service := newRequestLogTestService(db)
	now := time.Date(2026, 7, 24, 12, 0, 0, 0, time.UTC)
	createRetentionRow(t, db, 1, now.Add(-8*24*time.Hour))
	started := make(chan struct{}, 2)
	release := make(chan struct{})
	var calls atomic.Int32
	if err := db.Callback().Query().Before("gorm:query").Register("test:retention-isolation", func(tx *gorm.DB) {
		if tx.Statement.Table == "request_logs" {
			if calls.Add(1) == 1 {
				started <- struct{}{}
				<-release
			}
		}
	}); err != nil {
		t.Fatal(err)
	}
	firstDone := make(chan struct{})
	t.Cleanup(func() { close(release); <-firstDone })
	go func() { defer close(firstDone); service.Sweep(t.Context(), now) }()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("sweep did not start")
	}
	done := make(chan struct{})
	go func() { service.Sweep(t.Context(), now); close(done) }()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("overlapping sweep did not return")
	}
	if calls.Load() != 1 {
		t.Fatalf("overlapping sweep queried database: %d", calls.Load())
	}
}

func TestRetentionCleanupYieldsToBacklog(t *testing.T) {
	db := openRequestLogQueryDB(t)
	service := newRequestLogTestService(db)
	now := time.Date(2026, 7, 24, 12, 0, 0, 0, time.UTC)
	rows := make([]models.RequestLog, 0, retentionBatchSize+1)
	for i := 0; i <= retentionBatchSize; i++ {
		rows = append(rows, retentionRow(i+1, now.Add(-8*24*time.Hour)))
	}
	if err := db.CreateInBatches(rows, 200).Error; err != nil {
		t.Fatal(err)
	}
	deleted := make(chan struct{}, 1)
	if err := db.Callback().Delete().After("gorm:delete").Register("test:retention-backlog", func(tx *gorm.DB) {
		if tx.Statement.Table == "request_logs" {
			select {
			case deleted <- struct{}{}:
			default:
			}
		}
	}); err != nil {
		t.Fatal(err)
	}
	service.queue <- queuedEvent{}
	checkBacklogMetrics(t, service)
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() { defer close(done); service.Sweep(ctx, now) }()
	select {
	case <-deleted:
	case <-time.After(5 * time.Second):
		cancel()
		t.Fatal("first batch did not delete")
	}
	select {
	case <-done:
		t.Fatal("sweep ignored backlog")
	case <-time.After(50 * time.Millisecond):
	}
	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("sweep did not cancel")
	}
	var remaining int64
	if err := db.Model(&models.RequestLog{}).Count(&remaining).Error; err != nil {
		t.Fatal(err)
	}
	if remaining != 1 {
		t.Fatalf("remaining = %d, want 1", remaining)
	}
}
