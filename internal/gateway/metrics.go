package gateway

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"gpt-load/internal/metrics"
)

// gatewayMetricsCollector keeps gateway-side live counters and exposes them
// through Prometheus collectors without importing the HTTP handler layer.
type gatewayMetricsCollector struct {
	inFlight        atomic.Int64
	activeSSE       atomic.Int64
	activeWebSocket atomic.Int64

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
	gatewayMetricsOnce.Do(func() { gatewayMetrics = newGatewayMetricsCollector() })
	return gatewayMetrics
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
		Buckets: prometheus.DefBuckets,
	}, []string{"protocol"})
	c.firstByte = prometheus.NewHistogram(prometheus.HistogramOpts{
		Name:    "gptload_gateway_first_byte_seconds",
		Help:    "Stream attempt start to first upstream data byte.",
		Buckets: prometheus.DefBuckets,
	})
	c.firstGeneration = prometheus.NewHistogram(prometheus.HistogramOpts{
		Name:    "gptload_gateway_first_generation_event_seconds",
		Help:    "Stream attempt start to first valid generation event.",
		Buckets: prometheus.DefBuckets,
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
	c.upstreamCalls.Inc()
	if retry {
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
