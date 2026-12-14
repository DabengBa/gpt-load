package metrics

import (
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/prometheus/client_golang/prometheus"
)

func TestNewHandlerServesDedicatedRegistry(t *testing.T) {
	gin.SetMode(gin.TestMode)
	engine := gin.New()
	engine.GET("/metrics", NewHandler())
	recorder := httptest.NewRecorder()
	engine.ServeHTTP(recorder, httptest.NewRequest("GET", "/metrics", nil))
	body := recorder.Body.String()
	if !strings.Contains(body, "go_goroutines") {
		t.Fatalf("scrape missing runtime collector metric: %s", body)
	}
	if !strings.Contains(body, "go_gc_duration_seconds{quantile") {
		t.Fatalf("scrape missing runtime histogram: %s", body)
	}
}

func TestRegisterCollectorAddsToScrape(t *testing.T) {
	collector := prometheus.NewGauge(prometheus.GaugeOpts{Name: "gptload_test_registered_gauge", Help: "test"})
	collector.Set(2)
	engine := gin.New()
	engine.GET("/metrics", NewHandler())
	if err := RegisterCollector(collector); err != nil {
		t.Fatalf("register: %v", err)
	}
	recorder := httptest.NewRecorder()
	engine.ServeHTTP(recorder, httptest.NewRequest("GET", "/metrics", nil))
	if !strings.Contains(recorder.Body.String(), "gptload_test_registered_gauge 2") {
		t.Fatalf("registered collector missing from scrape")
	}
}

func TestQuotaMetricsScrape(t *testing.T) {
	ObserveQuotaStats(3, 2, 500)
	IncQuotaRejection("concurrency")
	IncQuotaEstimateUnavailable()
	IncQuotaSettlementFault()
	engine := gin.New()
	engine.GET("/metrics", NewHandler())
	recorder := httptest.NewRecorder()
	engine.ServeHTTP(recorder, httptest.NewRequest("GET", "/metrics", nil))
	body := recorder.Body.String()
	for _, want := range []string{
		"gptload_quota_concurrency_occupancy 3",
		"gptload_quota_reserved_requests 2",
		`gptload_quota_rejected_total{reason="concurrency"} 1`,
		"gptload_quota_estimate_unavailable_total 1",
		"gptload_quota_settlement_faults_total 1",
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("scrape missing %q: %s", want, body)
		}
	}
}

func TestIsGenerationEventExcludesHeartbeatEmptyAndPureRole(t *testing.T) {
	cases := []struct {
		name string
		kind string
		data []byte
		want bool
	}{
		{name: "heartbeat", data: []byte(": keep-alive\n\n")},
		{name: "empty delta", data: []byte(`{"choices":[{"delta":{"role":"assistant","content":""}}]}`)},
		{name: "ping", data: []byte(`{"type":"ping"}`)},
		{name: "empty", data: []byte("  \n")},
		{name: "pure role", data: []byte(`{"choices":[{"delta":{"role":"assistant"}}]}`)},
		{name: "text delta", data: []byte(`{"choices":[{"delta":{"content":"hi"}}]}`), want: true},
		{name: "tool call", kind: "responses", data: []byte(`{"type":"response.output_text.delta","delta":"hi"}`), want: true},
	}
	for _, tc := range cases {
		if got := IsGenerationEvent(tc.kind, tc.data); got != tc.want {
			t.Errorf("%s: IsGenerationEvent = %v, want %v", tc.name, got, tc.want)
		}
	}
}
