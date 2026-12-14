package requestlog

import (
	"github.com/prometheus/client_golang/prometheus"
	"testing"
)

func TestPersistenceMetricsCollectorReflectsStatsAndFailures(t *testing.T) {
	s := &Service{}
	s.droppedPersistFailedTotal.Add(1)
	s.accessQuotaCheckpointDegraded.Store(true)
	r := prometheus.NewRegistry()
	r.MustRegister(&liveLogStats{service: s})
	for range 2 {
		fs, err := r.Gather()
		if err != nil {
			t.Fatal(err)
		}
		var drops, degraded float64
		for _, f := range fs {
			switch f.GetName() {
			case "gptload_persistence_drops_total":
				for _, m := range f.Metric {
					if m.Label[0].GetValue() == "persist_failure" {
						drops = m.GetCounter().GetValue()
					}
				}
			case "gptload_persistence_checkpoint_degraded":
				degraded = f.Metric[0].GetGauge().GetValue()
			}
		}
		if drops != 1 || degraded != 1 {
			t.Fatal(drops, degraded)
		}
	}
}
func checkBacklogMetrics(t *testing.T, s *Service) {
	r := prometheus.NewRegistry()
	r.MustRegister(&liveLogStats{service: s})
	for range 2 {
		families, err := r.Gather()
		if err != nil {
			t.Fatal(err)
		}
		found := false
		for _, f := range families {
			if f.GetName() == "gptload_persistence_queue_depth" && f.Metric[0].GetGauge().GetValue() == 1 {
				found = true
			}
		}
		if !found {
			t.Fatal("queue depth not reported")
		}
	}
}
