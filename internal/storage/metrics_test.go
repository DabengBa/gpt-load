package storage

import (
	"testing"

	dto "github.com/prometheus/client_model/go"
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
