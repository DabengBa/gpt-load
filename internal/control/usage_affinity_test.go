package control

import (
	"encoding/json"
	"testing"
	"time"

	"gpt-load/internal/execution"
	"gpt-load/internal/pricing"
	"gpt-load/internal/protocol"
	"gpt-load/internal/requestlog"
)

func TestUsageAPIReturnsAffinityComparisonAndRetention(t *testing.T) {
	hitBP := int64(9000)
	p50 := int64(100)
	_ = p50
	savings := int64(1620)
	report := requestlog.UsageReport{
		Summary:                requestlog.UsageAggregate{RequestCount: 5, SuccessCount: 5},
		AffinityDetailRetained: true,
		AffinityComparison: []requestlog.AffinityComparisonGroup{{
			ClientModel: "ext-model", ChannelID: "openai", UpstreamModel: "gpt-test",
			Protocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion, Stream: true,
			HitCount: 2, MissCount: 2, FallbackCount: 1,
			Hit: requestlog.AffinityOutcomeStats{
				SampleCount: 2, PricedSampleCount: 2,
				UncachedInputTokens: 200, CacheReadTokens: 1800, NormalizedInputTokens: 2000,
				CacheReadShareBasisPoints: &hitBP, CacheNetSavingsNanoUSD: &savings,
				RequestFirstResponseSampleCount: 2, RequestFirstResponseLabel: "first_response",
				RequestFirstResponseP50Ms: &p50,
			},
			Miss:                        requestlog.AffinityOutcomeStats{SampleCount: 2, UncachedInputTokens: 1900, CacheReadTokens: 100},
			Fallback:                    requestlog.AffinityOutcomeStats{SampleCount: 1, RetriedCount: 1},
			RoutingReuseRateBasisPoints: nil,
		}},
	}
	now := time.Date(2026, time.December, 1, 12, 0, 0, 0, time.UTC)
	engine, _ := newUsageTestEngine(t, now, &recordingUsageStatReader{report: report})
	recorder := performUsageRequest(engine, "test-auth-key", "range=1h")
	if recorder.Code != 200 {
		t.Fatalf("status %d %s", recorder.Code, recorder.Body.String())
	}
	var envelope struct {
		Data struct {
			AffinityDetailRetained bool `json:"affinity_detail_retained"`
			AffinityComparison     []struct {
				ClientModel   string `json:"client_model"`
				ChannelID     string `json:"channel_id"`
				UpstreamModel string `json:"upstream_model"`
				Protocol      string `json:"protocol"`
				Operation     string `json:"operation"`
				Stream        bool   `json:"stream"`
				HitCount      int64  `json:"hit_count"`
				MissCount     int64  `json:"miss_count"`
				FallbackCount int64  `json:"fallback_count"`
				Hit           struct {
					SampleCount               int64   `json:"sample_count"`
					PricedSampleCount         int64   `json:"priced_sample_count"`
					CacheReadTokens           int64   `json:"cache_read_tokens"`
					CacheReadShareBasisPoints *int64  `json:"cache_read_share_basis_points"`
					CacheNetSavingsNanoUSD    *string `json:"cache_net_savings_nano_usd"`
					EstimatedCostNanoUSD      string  `json:"estimated_cost_nano_usd"`
					RequestFirstResponseLabel string  `json:"request_first_response_label"`
					RequestFirstResponseP50Ms *int64  `json:"request_first_response_p50_ms"`
				} `json:"hit"`
				RoutingReuseRateBasisPoints *int64 `json:"routing_reuse_rate_basis_points"`
				CacheReadDeltaBasisPoints   *int64 `json:"cache_read_delta_basis_points"`
			} `json:"affinity_comparison"`
		} `json:"data"`
	}
	if err := json.Unmarshal(recorder.Body.Bytes(), &envelope); err != nil {
		t.Fatal(err)
	}
	d := envelope.Data
	if !d.AffinityDetailRetained {
		t.Fatalf("retained=false body=%s", recorder.Body.String())
	}
	if len(d.AffinityComparison) != 1 {
		t.Fatalf("groups=%d body=%s", len(d.AffinityComparison), recorder.Body.String())
	}
	g := d.AffinityComparison[0]
	if g.HitCount != 2 || g.MissCount != 2 || g.FallbackCount != 1 || !g.Stream {
		t.Fatalf("group %+v", g)
	}
	if g.Hit.CacheNetSavingsNanoUSD == nil || *g.Hit.CacheNetSavingsNanoUSD != "1620" {
		t.Fatalf("savings %v", g.Hit.CacheNetSavingsNanoUSD)
	}
	if g.Hit.CacheReadShareBasisPoints == nil || *g.Hit.CacheReadShareBasisPoints != 9000 {
		t.Fatalf("share %v", g.Hit.CacheReadShareBasisPoints)
	}
	if g.RoutingReuseRateBasisPoints != nil {
		t.Fatalf("reuse must be null when nil (derivation happens in requestlog), got %d", *g.RoutingReuseRateBasisPoints)
	}
	// retained=false variant must surface empty list (not null) and no fake diff
	report.AffinityDetailRetained = false
	report.AffinityComparison = nil
	engine2, _ := newUsageTestEngine(t, now, &recordingUsageStatReader{report: report})
	rec2 := performUsageRequest(engine2, "test-auth-key", "range=1h")
	if rec2.Code != 200 {
		t.Fatalf("status2 %d %s", rec2.Code, rec2.Body.String())
	}
	var env2 struct {
		Data struct {
			AffinityDetailRetained bool              `json:"affinity_detail_retained"`
			AffinityComparison     []json.RawMessage `json:"affinity_comparison"`
		} `json:"data"`
	}
	if err := json.Unmarshal(rec2.Body.Bytes(), &env2); err != nil {
		t.Fatal(err)
	}
	if env2.Data.AffinityDetailRetained || len(env2.Data.AffinityComparison) != 0 {
		t.Fatalf("expired retained=%v groups=%d body=%s", env2.Data.AffinityDetailRetained, len(env2.Data.AffinityComparison), rec2.Body.String())
	}
	var _ = pricing.ModeStandard
}
