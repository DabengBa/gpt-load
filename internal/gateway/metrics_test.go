package gateway

import (
	dto "github.com/prometheus/client_model/go"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"gpt-load/internal/metrics"
)

func TestGatewayMetricsCollectorTracksLifecycleAndStreamEvents(t *testing.T) {
	collector := newGatewayMetricsCollector()
	registry := prometheus.NewRegistry()
	if err := registry.Register(collector); err != nil {
		t.Fatalf("register collector: %v", err)
	}
	started := time.Unix(1, 0)
	collector.requestStarted("openai")
	collector.upstreamAttempt(true)
	collector.websocketStarted()
	collector.streamFirstByte(started, started.Add(2*time.Millisecond))
	collector.streamGenerationEvent(started, started.Add(3*time.Millisecond))
	collector.sseStarted()
	if got := collector.activeSSE.Load(); got != 1 {
		t.Fatalf("active SSE = %d, want 1", got)
	}
	collector.requestFinished("openai", started, started.Add(4*time.Millisecond))
	collector.websocketStopped()
	collector.sseStopped()
	if got := collector.inFlight.Load(); got != 0 {
		t.Fatalf("in-flight = %d, want 0", got)
	}
	if got := collector.activeSSE.Load(); got != 0 || collector.activeWebSocket.Load() != 0 {
		t.Fatalf("active streams = (%d,%d), want zero", collector.activeSSE.Load(), collector.activeWebSocket.Load())
	}
	families, err := registry.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	if len(families) == 0 {
		t.Fatal("gather returned no metric families")
	}
	if metrics.IsGenerationEvent("chat", []byte(`{"choices":[{"delta":{"role":"assistant"}}]}`)) {
		t.Fatal("pure role frame must not count as generation event")
	}
	if !metrics.IsGenerationEvent("chat", []byte(`{"choices":[{"delta":{"content":"hi"}}]}`)) {
		t.Fatal("content delta must count as generation event")
	}
}

func TestGatewayMetricsReturnToZero(t *testing.T) {
	c := newGatewayMetricsCollector()
	c.sseStarted()
	c.sseStopped()
	c.websocketStarted()
	c.websocketStopped()
	for _, k := range []string{"sse", "websocket"} {
		var m dto.Metric
		if err := c.activeStreams.WithLabelValues(k).Write(&m); err != nil || m.GetGauge().GetValue() != 0 {
			t.Fatalf("%s %v %v", k, &m, err)
		}
	}
}
