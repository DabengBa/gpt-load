// Package storage metrics support exposes aggregate database pool counters for
// the Prometheus registry without importing runtime packages.
package storage

import (
	"database/sql"
	"errors"
	"github.com/prometheus/client_golang/prometheus"
	"gorm.io/gorm"
	"sync"
	"time"

	"gpt-load/internal/metrics"
)

// DBStats is the minimal subset of database/sql.DBStats consumed by metrics.
type DBStats struct {
	WaitCount          int64
	WaitDurationNanos  int64
	MaxOpenConnections int
	InUse              int
}

// SQLiteMetricsCollector reports connection pool state from database/sql.
type SQLiteMetricsCollector struct {
	pool         *sql.DB
	mu           sync.Mutex
	last         DBStats
	waitDuration prometheus.Counter
	waitTotal    prometheus.Counter
	openMax      prometheus.Gauge
	inUse        prometheus.Gauge
}

// NewSQLiteMetricsCollector creates a collector for SQLite pool statistics.
func NewSQLiteMetricsCollector() *SQLiteMetricsCollector {
	c := &SQLiteMetricsCollector{
		waitDuration: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "gptload_sqlite_wait_seconds_total",
			Help: "Cumulative time spent waiting for a SQLite connection.",
		}),
		waitTotal: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "gptload_sqlite_wait_total",
			Help: "Cumulative SQLite connection waits.",
		}),
		openMax: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "gptload_sqlite_max_open_connections",
			Help: "Configured maximum open SQLite connections.",
		}),
		inUse: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "gptload_sqlite_in_use_connections",
			Help: "SQLite connections currently in use.",
		}),
	}

	return c
}

func (c *SQLiteMetricsCollector) Describe(ch chan<- *prometheus.Desc) {
	c.waitDuration.Describe(ch)
	c.waitTotal.Describe(ch)
	c.openMax.Describe(ch)
	c.inUse.Describe(ch)
}

func (c *SQLiteMetricsCollector) Collect(ch chan<- prometheus.Metric) {
	if c.pool != nil {
		c.mu.Lock()
		v := c.pool.Stats()
		c.Observe(DBStats{v.WaitCount, int64(v.WaitDuration), v.MaxOpenConnections, v.InUse})
		c.mu.Unlock()
	}
	c.waitDuration.Collect(ch)
	c.waitTotal.Collect(ch)
	c.openMax.Collect(ch)
	c.inUse.Collect(ch)
}

// Observe records a database/sql.DBStats snapshot.
func (c *SQLiteMetricsCollector) Observe(stats DBStats) {
	c.waitDuration.Add(float64(stats.WaitDurationNanos-c.last.WaitDurationNanos) / 1e9)
	c.waitTotal.Add(float64(stats.WaitCount - c.last.WaitCount))
	c.last = stats
	c.openMax.Set(float64(stats.MaxOpenConnections))
	c.inUse.Set(float64(stats.InUse))
}

var sqliteWrite = prometheus.NewHistogram(prometheus.HistogramOpts{Name: "gptload_sqlite_write_duration_seconds", Help: "SQLite ORM write time."})

func registerSQLite(db *gorm.DB, pool *sql.DB) error {
	c := NewSQLiteMetricsCollector()
	c.pool = pool
	_ = metrics.RegisterCollector(c)
	_ = metrics.RegisterCollector(sqliteWrite)
	if pool != nil {
		metrics.SetSQLiteSource(func() metrics.SQLiteStats {
			v := pool.Stats()
			return metrics.SQLiteStats{
				WaitCount:          v.WaitCount,
				WaitDurationNanos:  int64(v.WaitDuration),
				MaxOpenConnections: v.MaxOpenConnections,
				InUse:              v.InUse,
			}
		})
	}
	before := func(tx *gorm.DB) { tx.InstanceSet("metrics:start", time.Now()) }
	after := func(tx *gorm.DB) {
		if at, ok := tx.InstanceGet("metrics:start"); ok {
			sqliteWrite.Observe(time.Since(at.(time.Time)).Seconds())
		}
	}
	// Do not attach gorm:raw: read queries using db.Raw must not pollute the
	// SQLite write-duration histogram. Note that db.Exec also routes through
	// gorm:raw, so rare maintenance Exec statements are excluded as well;
	// hot-path writes (CreateInBatches/Delete) remain covered.
	return errors.Join(
		db.Callback().Create().Before("gorm:create").Register("metrics:start", before),
		db.Callback().Create().After("gorm:create").Register("metrics:end", after),
		db.Callback().Update().Before("gorm:update").Register("metrics:start", before),
		db.Callback().Update().After("gorm:update").Register("metrics:end", after),
		db.Callback().Delete().Before("gorm:delete").Register("metrics:start", before),
		db.Callback().Delete().After("gorm:delete").Register("metrics:end", after),
	)
}
