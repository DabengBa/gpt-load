// Package metrics owns the independent Prometheus registry and helpers shared
// by gateway, persistence, quota and storage collectors. It imports no other
// internal package, so those packages can report without an import cycle.
package metrics

import (
	"encoding/json"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/gin-gonic/gin"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

var registry = prometheus.NewRegistry()
var collectorMu sync.Mutex
var registered = map[prometheus.Collector]struct{}{}
var quotaMetrics = newQuotaMetrics()

func init() {
	registry.MustRegister(collectors.NewGoCollector())
	_ = registry.Register(quotaMetrics)
}

type quotaMetricsCollector struct {
	occupancy           prometheus.Gauge
	reservedRequests    prometheus.Gauge
	reservedNanoUSD     prometheus.Gauge
	rejected            *prometheus.CounterVec
	estimateUnavailable prometheus.Counter
	settlementFaults    prometheus.Counter
}

func newQuotaMetrics() *quotaMetricsCollector {
	return &quotaMetricsCollector{
		occupancy: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "gptload_quota_concurrency_occupancy",
			Help: "Access quota concurrency slots currently occupied.",
		}),
		reservedRequests: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "gptload_quota_reserved_requests",
			Help: "Logical requests with an active quota reservation.",
		}),
		reservedNanoUSD: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "gptload_quota_reserved_nano_usd",
			Help: "Reserved quota amount in nano USD.",
		}),
		rejected: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "gptload_quota_rejected_total",
			Help: "Quota rejections by bounded reason.",
		}, []string{"reason"}),
		estimateUnavailable: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "gptload_quota_estimate_unavailable_total",
			Help: "Reservations made without a usable cost estimate.",
		}),
		settlementFaults: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "gptload_quota_settlement_faults_total",
			Help: "Quota settlement completion faults.",
		}),
	}
}

func (c *quotaMetricsCollector) Describe(ch chan<- *prometheus.Desc) {
	c.occupancy.Describe(ch)
	c.reservedRequests.Describe(ch)
	c.reservedNanoUSD.Describe(ch)
	c.rejected.Describe(ch)
	c.estimateUnavailable.Describe(ch)
	c.settlementFaults.Describe(ch)
}

// GatewayStats is a lock-free aggregate snapshot of live gateway counters.
type GatewayStats struct {
	InFlight        int64
	ActiveSSE       int64
	ActiveWebSocket int64
	UpstreamCalls   uint64
	UpstreamRetries uint64
}

// QuotaStats is an aggregate snapshot of access-quota runtime counters.
type QuotaStats struct {
	InFlight            int64
	ReservedRequests    int64
	ReservedNanoUSD     int64
	ConcurrencyRejected uint64
	BudgetRejected      uint64
	OverflowFaultTotal  uint64
}

// SQLiteStats is a minimal snapshot of the writer database/sql pool.
type SQLiteStats struct {
	WaitCount          int64
	WaitDurationNanos  int64
	MaxOpenConnections int
	InUse              int
}

var (
	quotaSource      atomic.Pointer[func() (int64, int64, int64)]
	quotaStatsSource atomic.Pointer[func() QuotaStats]
	gatewaySource    atomic.Pointer[func() GatewayStats]
	sqliteSource     atomic.Pointer[func() SQLiteStats]
)

func SetQuotaSource(f func() (int64, int64, int64)) {
	if f == nil {
		quotaSource.Store(nil)
		return
	}
	quotaSource.Store(&f)
}

func SetQuotaStatsSource(f func() QuotaStats) {
	if f == nil {
		quotaStatsSource.Store(nil)
		return
	}
	quotaStatsSource.Store(&f)
}

func SetGatewaySource(f func() GatewayStats) {
	if f == nil {
		gatewaySource.Store(nil)
		return
	}
	gatewaySource.Store(&f)
}

func SetSQLiteSource(f func() SQLiteStats) {
	if f == nil {
		sqliteSource.Store(nil)
		return
	}
	sqliteSource.Store(&f)
}

func CurrentGatewayStats() GatewayStats {
	if f := gatewaySource.Load(); f != nil {
		return (*f)()
	}
	return GatewayStats{}
}

func CurrentQuotaStats() QuotaStats {
	if f := quotaStatsSource.Load(); f != nil {
		return (*f)()
	}
	if f := quotaSource.Load(); f != nil {
		inFlight, reservedRequests, reservedNanoUSD := (*f)()
		return QuotaStats{
			InFlight:         inFlight,
			ReservedRequests: reservedRequests,
			ReservedNanoUSD:  reservedNanoUSD,
		}
	}
	return QuotaStats{}
}

func CurrentSQLiteStats() SQLiteStats {
	if f := sqliteSource.Load(); f != nil {
		return (*f)()
	}
	return SQLiteStats{}
}
func (c *quotaMetricsCollector) Collect(ch chan<- prometheus.Metric) {
	if f := quotaSource.Load(); f != nil {
		slots, n, amount := (*f)()
		ObserveQuotaStats(slots, n, float64(amount))
	}
	c.occupancy.Collect(ch)
	c.reservedRequests.Collect(ch)
	c.reservedNanoUSD.Collect(ch)
	c.rejected.Collect(ch)
	c.estimateUnavailable.Collect(ch)
	c.settlementFaults.Collect(ch)
}

// ObserveQuotaStats records aggregate runtime quota statistics. Callers must
// pass only aggregate values; no request, credential or key identifiers are
// accepted as labels.
func ObserveQuotaStats(inFlight, reservedRequests int64, reservedNanoUSD float64) {
	quotaMetrics.occupancy.Set(float64(inFlight))
	quotaMetrics.reservedRequests.Set(float64(reservedRequests))
	quotaMetrics.reservedNanoUSD.Set(reservedNanoUSD)
}

// IncQuotaRejection records a bounded quota rejection reason.
func IncQuotaRejection(reason string) {
	switch reason {
	case "concurrency", "budget":
		quotaMetrics.rejected.WithLabelValues(reason).Inc()
	default:
		quotaMetrics.rejected.WithLabelValues("budget").Inc()
	}
}

// IncQuotaEstimateUnavailable marks a reservation without a usable estimate.
func IncQuotaEstimateUnavailable() { quotaMetrics.estimateUnavailable.Inc() }

// IncQuotaSettlementFault marks a failed quota settlement completion.
func IncQuotaSettlementFault() { quotaMetrics.settlementFaults.Inc() }

// RegisterCollector adds a package-owned collector to the shared registry.
// Duplicate registration (for example from a focused test that constructs two
// services in one process) is ignored because the collectors are identical.
func RegisterCollector(collector prometheus.Collector) error {
	if collector == nil {
		return nil
	}
	collectorMu.Lock()
	defer collectorMu.Unlock()
	if _, ok := registered[collector]; ok {
		return nil
	}
	if err := registry.Register(collector); err != nil {
		if _, ok := err.(prometheus.AlreadyRegisteredError); ok {
			return nil
		}
		return err
	}
	registered[collector] = struct{}{}
	return nil
}

// Collector returns the shared registry, allowing assembly code to attach
// additional collectors or inspect the exact scrape source.
func Collector() prometheus.Gatherer { return registry }

// NewHandler returns the gin handler mounted by the admin plane at /metrics.
// Signature: func NewHandler() gin.HandlerFunc. Callers are responsible for
// METRICS_ENABLED and admin authentication/route registration.
func NewHandler() gin.HandlerFunc {
	handler := promhttp.HandlerFor(registry, promhttp.HandlerOpts{})
	return func(c *gin.Context) {
		handler.ServeHTTP(c.Writer, c.Request)
	}
}

// IsGenerationEvent decides whether a stream event contains generated content.
// Heartbeats, empty frames and metadata-only role frames are excluded from
// TTFT-to-generation observations.
func IsGenerationEvent(kind string, data []byte) bool {
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" || strings.HasPrefix(trimmed, ":") || strings.Contains(trimmed, "[DONE]") {
		return false
	}
	var payload any
	if json.Unmarshal(data, &payload) != nil {
		return false
	}
	root, ok := payload.(map[string]any)
	if !ok {
		return false
	}
	if _, chat := root["choices"]; chat {
		return hasChatGenerationSignal(root)
	}
	for _, key := range []string{"delta", "candidates", "content_block", "parts", "text"} {
		if hasGenerationSignal(root[key]) {
			return true
		}
	}
	return false
}

// hasChatGenerationSignal excludes Chat metadata-only role frames while
// allowing content, refusal, reasoning and tool-call deltas.
func hasChatGenerationSignal(value any) bool {
	root, ok := value.(map[string]any)
	if !ok {
		return hasGenerationSignal(value)
	}
	choices, ok := root["choices"].([]any)
	if !ok {
		return hasGenerationSignal(root)
	}
	for _, choice := range choices {
		choiceMap, ok := choice.(map[string]any)
		if !ok {
			continue
		}
		delta, ok := choiceMap["delta"].(map[string]any)
		if !ok {
			continue
		}
		for key, child := range delta {
			switch key {
			case "role", "index":
				continue
			}
			if hasGenerationSignal(child) {
				return true
			}
		}
	}
	return false
}

func hasGenerationSignal(value any) bool {
	switch typed := value.(type) {
	case map[string]any:
		for key, child := range typed {
			switch key {
			case "type", "kind", "role", "index", "finish_reason", "id", "created", "model", "object", "response_id":
				continue
			}
			if hasGenerationSignal(child) {
				return true
			}
		}
	case []any:
		for _, child := range typed {
			if hasGenerationSignal(child) {
				return true
			}
		}
	case string:
		return typed != ""
	default:
		return false
	}
	return false
}
