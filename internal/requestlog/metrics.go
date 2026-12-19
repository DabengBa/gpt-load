package requestlog

import (
	"github.com/prometheus/client_golang/prometheus"
	"gpt-load/internal/metrics"
)

var batchDuration = prometheus.NewHistogram(prometheus.HistogramOpts{Name: "gptload_persistence_batch_write_duration_seconds", Help: "Log batch persistence duration."})

type liveLogStats struct{ service *Service }

func (c *liveLogStats) Describe(ch chan<- *prometheus.Desc) { prometheus.DescribeByCollect(c, ch) }
func (c *liveLogStats) Collect(ch chan<- prometheus.Metric) {
	s := c.service.Stats()
	emit := func(name string, value float64, kind prometheus.ValueType) {
		ch <- prometheus.MustNewConstMetric(prometheus.NewDesc("gptload_persistence_"+name, name, nil, nil), kind, value)
	}
	emit("queue_depth", float64(s.QueueDepth), prometheus.GaugeValue)
	emit("queue_capacity", float64(s.QueueCapacity), prometheus.GaugeValue)
	emit("checkpoint_failures_total", float64(s.AccessQuotaCheckpointWriteFailureTotal), prometheus.CounterValue)
	var degraded float64
	if s.AccessQuotaCheckpointDegraded {
		degraded = 1
	}
	emit("checkpoint_degraded", degraded, prometheus.GaugeValue)
	drop := prometheus.NewDesc("gptload_persistence_drops_total", "Dropped request logs.", []string{"reason"}, nil)
	for reason, v := range map[string]uint64{"not_running": s.DroppedNotRunningTotal, "queue_full": s.DroppedQueueFullTotal, "stopping": s.DroppedStoppingTotal, "persist_failure": s.DroppedPersistFailedTotal, "shutdown": s.DroppedShutdownTotal} {
		ch <- prometheus.MustNewConstMetric(drop, prometheus.CounterValue, float64(v), reason)
	}
}
func registerPersistence(s *Service) {
	_ = metrics.RegisterCollector(batchDuration)
	_ = metrics.RegisterCollector(&liveLogStats{service: s})
	if r := s.accessQuota; r != nil {
		metrics.SetQuotaSource(func() (int64, int64, int64) { v := r.Stats(); return v.InFlight, v.ReservedRequests, v.ReservedNanoUSD })
		metrics.SetQuotaStatsSource(func() metrics.QuotaStats {
			v := r.Stats()
			return metrics.QuotaStats{
				InFlight:            v.InFlight,
				ReservedRequests:    v.ReservedRequests,
				ReservedNanoUSD:     v.ReservedNanoUSD,
				ConcurrencyRejected: v.ConcurrencyRejected,
				BudgetRejected:      v.BudgetRejected,
				OverflowFaultTotal:  v.OverflowFaultTotal,
			}
		})
	}
}
