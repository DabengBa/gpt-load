package gateway

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"gpt-load/internal/metrics"
)

// llmDurationBuckets covers fast non-stream responses (<50ms) through long
// reasoning streams (300s). Note: replacing prometheus.DefBuckets in place
// breaks historical histogram_quantile() continuity across the rollout window.
var llmDurationBuckets = []float64{0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300}

// gatewayMetricsCollector keeps gateway-side live counters and exposes them
// through Prometheus collectors without importing the HTTP handler layer.
type gatewayMetricsCollector struct {
	inFlight             atomic.Int64
	activeSSE            atomic.Int64
	activeWebSocket      atomic.Int64
	upstreamCallsCount   atomic.Uint64
	upstreamRetriesCount atomic.Uint64

	requestsInFlight prometheus.GaugeFunc
	activeStreams    *prometheus.GaugeVec
	requestDuration  *prometheus.HistogramVec
	firstByte        prometheus.Histogram
	firstGeneration  prometheus.Histogram
	upstreamCalls    prometheus.Counter
	upstreamRetries  prometheus.Counter
}

var (
	gatewayMetricsOnce sync.Once
	gatewayMetrics     *gatewayMetricsCollector
)

func sharedGatewayMetrics() *gatewayMetricsCollector {
	gatewayMetricsOnce.Do(func() {
		gatewayMetrics = newGatewayMetricsCollector()
		metrics.SetGatewaySource(gatewayMetrics.Stats)
	})
	return gatewayMetrics
}

func (c *gatewayMetricsCollector) Stats() metrics.GatewayStats {
	if c == nil {
		return metrics.GatewayStats{}
	}
	return metrics.GatewayStats{
		InFlight:        c.inFlight.Load(),
		ActiveSSE:       c.activeSSE.Load(),
		ActiveWebSocket: c.activeWebSocket.Load(),
		UpstreamCalls:   c.upstreamCallsCount.Load(),
		UpstreamRetries: c.upstreamRetriesCount.Load(),
	}
}

func newGatewayMetricsCollector() *gatewayMetricsCollector {
	c := &gatewayMetricsCollector{}
	c.requestsInFlight = prometheus.NewGaugeFunc(prometheus.GaugeOpts{
		Name: "gptload_gateway_requests_in_flight",
		Help: "Gateway HTTP requests currently in flight.",
	}, func() float64 { return float64(c.inFlight.Load()) })
	c.activeStreams = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Name: "gptload_gateway_active_streams",
		Help: "Active gateway streams by kind.",
	}, []string{"kind"})
	c.requestDuration = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Name:    "gptload_gateway_request_duration_seconds",
		Help:    "Gateway request duration by protocol.",
		Buckets: llmDurationBuckets,
	}, []string{"protocol"})
	c.firstByte = prometheus.NewHistogram(prometheus.HistogramOpts{
		Name:    "gptload_gateway_first_byte_seconds",
		Help:    "Stream attempt start to first upstream data byte.",
		Buckets: llmDurationBuckets,
	})
	c.firstGeneration = prometheus.NewHistogram(prometheus.HistogramOpts{
		Name:    "gptload_gateway_first_generation_event_seconds",
		Help:    "Stream attempt start to first valid generation event.",
		Buckets: llmDurationBuckets,
	})
	c.upstreamCalls = prometheus.NewCounter(prometheus.CounterOpts{
		Name: "gptload_gateway_upstream_calls_total",
		Help: "Upstream attempts started by the gateway.",
	})
	c.upstreamRetries = prometheus.NewCounter(prometheus.CounterOpts{
		Name: "gptload_gateway_upstream_retries_total",
		Help: "Retry attempts started by the gateway.",
	})
	_ = metrics.RegisterCollector(c)
	return c
}

func (c *gatewayMetricsCollector) Describe(ch chan<- *prometheus.Desc) {
	c.requestsInFlight.Describe(ch)
	c.activeStreams.Describe(ch)
	c.requestDuration.Describe(ch)
	c.firstByte.Describe(ch)
	c.firstGeneration.Describe(ch)
	c.upstreamCalls.Describe(ch)
	c.upstreamRetries.Describe(ch)
}

func (c *gatewayMetricsCollector) Collect(ch chan<- prometheus.Metric) {
	c.requestsInFlight.Collect(ch)
	c.activeStreams.Collect(ch)
	c.requestDuration.Collect(ch)
	c.firstByte.Collect(ch)
	c.firstGeneration.Collect(ch)
	c.upstreamCalls.Collect(ch)
	c.upstreamRetries.Collect(ch)
}

func (c *gatewayMetricsCollector) requestStarted(protocol string) {
	if c == nil {
		return
	}
	c.inFlight.Add(1)
	c.requestDuration.WithLabelValues(protocol) // warm the bounded protocol label
}

func (c *gatewayMetricsCollector) requestFinished(protocol string, started time.Time, finished time.Time) {
	if c == nil {
		return
	}
	c.inFlight.Add(-1)
	if !started.IsZero() && finished.After(started) {
		c.requestDuration.WithLabelValues(protocol).Observe(finished.Sub(started).Seconds())
	}
}

func (c *gatewayMetricsCollector) upstreamAttempt(retry bool) {
	if c == nil {
		return
	}
	c.upstreamCallsCount.Add(1)
	c.upstreamCalls.Inc()
	if retry {
		c.upstreamRetriesCount.Add(1)
		c.upstreamRetries.Inc()
	}
}

func (c *gatewayMetricsCollector) sseStarted() {
	if c == nil {
		return
	}
	c.activeSSE.Add(1)
	c.activeStreams.WithLabelValues("sse").Inc()
}

func (c *gatewayMetricsCollector) sseStopped() {
	if c == nil {
		return
	}
	c.activeSSE.Add(-1)
	c.activeStreams.WithLabelValues("sse").Dec()
}

func (c *gatewayMetricsCollector) websocketStarted() {
	if c == nil {
		return
	}
	c.activeWebSocket.Add(1)
	c.activeStreams.WithLabelValues("websocket").Inc()
}

func (c *gatewayMetricsCollector) websocketStopped() {
	if c == nil {
		return
	}
	c.activeWebSocket.Add(-1)
	c.activeStreams.WithLabelValues("websocket").Dec()
}

func (c *gatewayMetricsCollector) streamFirstByte(started, at time.Time) {
	if c == nil || started.IsZero() || !at.After(started) {
		return
	}
	c.firstByte.Observe(at.Sub(started).Seconds())
}

func (c *gatewayMetricsCollector) streamGenerationEvent(started, at time.Time) {
	if c == nil || started.IsZero() || !at.After(started) {
		return
	}
	c.firstGeneration.Observe(at.Sub(started).Seconds())
}
