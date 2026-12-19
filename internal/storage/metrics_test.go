package storage

import (
	"testing"

	dto "github.com/prometheus/client_model/go"

	"gpt-load/internal/platform/config"
)

func TestSQLiteMetricsCollectorRecordsStats(t *testing.T) {
	collector := NewSQLiteMetricsCollector()
	collector.Observe(DBStats{
		WaitCount: 2, WaitDurationNanos: 3_000_000,
		MaxOpenConnections: 4, InUse: 1,
	})
	metric := &dto.Metric{}
	if err := collector.waitTotal.Write(metric); err != nil {
		t.Fatalf("write wait total: %v", err)
	}
	if metric.GetCounter().GetValue() != 2 {
		t.Fatalf("wait total = %v, want 2", metric.GetCounter().GetValue())
	}
	if err := collector.waitDuration.Write(metric); err != nil {
		t.Fatalf("write wait duration: %v", err)
	}
	if metric.GetCounter().GetValue() < 0.0029 || metric.GetCounter().GetValue() > 0.0031 {
		t.Fatalf("wait duration = %v, want 0.003", metric.GetCounter().GetValue())
	}
}

func TestRegisterSQLiteExcludesRawReadsFromWriteHistogram(t *testing.T) {
	db, err := openSQLite("file::memory:?cache=shared", config.DatabaseSourceExternal)
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatalf("get sql db: %v", err)
	}
	defer func() { _ = sqlDB.Close() }()

	before := &dto.Metric{}
	if err := sqliteWrite.Write(before); err != nil {
		t.Fatalf("write before: %v", err)
	}
	var one int
	if err := db.Raw("SELECT 1").Scan(&one).Error; err != nil {
		t.Fatalf("raw query: %v", err)
	}
	after := &dto.Metric{}
	if err := sqliteWrite.Write(after); err != nil {
		t.Fatalf("write after: %v", err)
	}
	if after.GetHistogram().GetSampleCount() != before.GetHistogram().GetSampleCount() {
		t.Fatalf("raw read changed write histogram count: before=%d after=%d",
			before.GetHistogram().GetSampleCount(), after.GetHistogram().GetSampleCount())
	}
}
