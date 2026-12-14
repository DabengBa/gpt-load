package requestlog

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"gpt-load/internal/execution"
	"gpt-load/internal/pricing"
	"gpt-load/internal/protocol"
	"gpt-load/internal/storage/models"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
)

func affinityLine(code string, qty, rate, amount int64) pricing.ReceiptLine {
	return pricing.ReceiptLine{Code: code, Quantity: qty, RateNanoUSDPerMillion: &rate,
		Multiplier: pricing.Multiplier{Numerator: 1, Denominator: 1},
		State:      pricing.ReceiptLinePriced, AmountNanoUSD: &amount}
}
func affinityLineMult(code string, qty, rate, num, den, amount int64) pricing.ReceiptLine {
	return pricing.ReceiptLine{Code: code, Quantity: qty, RateNanoUSDPerMillion: &rate,
		Multiplier: pricing.Multiplier{Numerator: num, Denominator: den},
		State:      pricing.ReceiptLinePriced, AmountNanoUSD: &amount}
}
func affinityReceipt(channelID, model string, lines []pricing.ReceiptLine) *pricing.Receipt {
	total := int64(0)
	for _, l := range lines {
		if l.AmountNanoUSD != nil {
			total += *l.AmountNanoUSD
		}
	}
	return &pricing.Receipt{SchemaVersion: 7, Method: pricing.ReceiptMethodUnitRateSum, MethodVersion: 1, Currency: "USD", PricingMode: pricing.ModeStandard,
		Rule: pricing.ReceiptRule{ChannelID: channelID, ModelID: model}, LineItems: lines, TotalNanoUSD: total}
}

// tokensToLines converts token counts into priced receipt lines using fixed rates.
// rates: input 1000 nano/M, cacheRead 100, cacheWrite(rate), output 2000. Amount = qty*rate/1e6 exactly chosen divisible.
func fullLines(uncached, read, w5, w1h, out int64) []pricing.ReceiptLine {
	lines := []pricing.ReceiptLine{}
	if uncached > 0 {
		lines = append(lines, affinityLine("input", uncached, 1_000_000, uncached*1))
	}
	if read > 0 {
		lines = append(lines, affinityLine("cache_read", read, 100_000, (read*100_000+500_000)/1_000_000))
	}
	if w5 > 0 {
		lines = append(lines, affinityLine("cache_write_5m", w5, 1_000_000, w5*1))
	}
	if w1h > 0 {
		lines = append(lines, affinityLineMult("cache_write_1h", w1h, 1_000_000, 8, 5, w1h*8/5))
	}
	if out > 0 {
		lines = append(lines, affinityLine("output", out, 2_000_000, out*2))
	}
	return lines
}

func iptr(v int64) *int64 { return &v }

func TestAffinityComparisonGroupsAndPercentiles(t *testing.T) {
	// Two comparability groups differ by stream: must not mix.
	// Group A (stream=true): hit x2, miss x2, fallback x1 (retried)
	// Group B (stream=false): hit x1
	mk := func(outcome string, uncached, read, w5, w1h, out int64, attemptCount int, firstReq, firstUp int64, stream bool, completed time.Time, inputScale string) affinitySample {
		_ = inputScale
		toks := usage.Tokens{UncachedInput: uncached, CacheRead: read, CacheWrite5M: w5, CacheWrite1H: w1h, Output: out}
		rec := affinityReceipt("openai", "gpt-test", fullLines(uncached, read, w5, w1h, out))
		savings, priced := cacheNetSavingsForSample(rec, toks)
		return affinitySample{
			ClientModel: "ext-model", ChannelID: "openai", UpstreamModel: "gpt-test",
			Protocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion,
			Stream: stream, CompletedAtMS: completed.UnixMilli(),
			Outcome: outcome, AttemptCount: attemptCount,
			Tokens: toks, Receipt: rec,
			FirstResponseMs: iptr(firstReq), FinalAttemptFirstResponseMs: iptr(firstUp),
			UsageState:       usage.StateComplete,
			InputScaleTokens: uncached + read + w5 + w1h,
			Priced:           priced, NetSavingsNanoUSD: savings, HasNetSavings: priced,
			RequestFirstResponseSample: stream, FinalAttemptFirstResponseSample: stream,
		}
	}
	base := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	samples := []affinitySample{
		mk("hit", 100, 900, 0, 0, 50, 1, 100, 80, true, base, "s"),
		mk("hit", 100, 900, 0, 0, 50, 1, 200, 160, true, base, "s"),
		mk("miss", 1000, 0, 0, 0, 50, 1, 1000, 900, true, base, "s"),
		mk("miss", 900, 100, 0, 0, 50, 1, 300, 250, true, base, "s"),
		mk("fallback", 500, 500, 0, 0, 50, 2, 5000, 400, true, base, "s"), // retried split
		mk("hit", 100, 900, 0, 0, 50, 1, 50, 40, false, base, "s"),
		// excluded: unknown outcome, no signal, failure-state usage, unsplittable unknown writes
		mk("", 100, 900, 0, 0, 50, 1, 100, 80, true, base, "s"),
		mk("none", 100, 900, 0, 0, 50, 1, 100, 80, true, base, "s"),
	}
	// unsplittable: receipt exists but unknown write qty positive -> excluded from cache cost
	bad := mk("hit", 100, 900, 0, 0, 50, 1, 100, 80, true, base, "s")
	bad.Tokens.CacheWriteUnknown = 10
	bad.Receipt = affinityReceipt("openai", "gpt-test", append(fullLines(100, 900, 0, 0, 50),
		pricing.ReceiptLine{Code: "cache_write", Quantity: 10, Multiplier: pricing.Multiplier{Numerator: 1, Denominator: 1}, State: pricing.ReceiptLineUnpriced}))
	samples = append(samples, bad)

	groups := buildAffinityComparisonGroups(samples)
	if len(groups) != 2 {
		t.Fatalf("groups = %d, want 2 (stream split); %+v", len(groups), groups)
	}
	// find stream=true group
	var g *AffinityComparisonGroup
	for i := range groups {
		if groups[i].Stream {
			g = &groups[i]
		}
	}
	if g == nil {
		t.Fatal("stream group missing")
	}
	if g.HitCount != 2 || g.MissCount != 2 || g.FallbackCount != 1 {
		t.Fatalf("counts hit=%d miss=%d fb=%d", g.HitCount, g.MissCount, g.FallbackCount)
	}
	if g.Hit.SampleCount != 2 || g.Miss.SampleCount != 2 || g.Fallback.SampleCount != 1 {
		t.Fatalf("sample counts %+v %+v %+v", g.Hit, g.Miss, g.Fallback)
	}
	// retry split: hit/miss unaffected (attempt=1); fallback retried group only
	if g.Hit.RetriedCount != 0 || g.Fallback.RetriedCount != 1 {
		t.Fatalf("retried hit=%d fb=%d", g.Hit.RetriedCount, g.Fallback.RetriedCount)
	}
	// cache read share: hit =1800/(200+1800)=0.9 ; miss=100/(1900+100)=0.05 ; diff=85pp
	if g.Hit.CacheReadShareBasisPoints == nil || *g.Hit.CacheReadShareBasisPoints != 9000 {
		t.Fatalf("hit share %v", g.Hit.CacheReadShareBasisPoints)
	}
	if g.Miss.CacheReadShareBasisPoints == nil || *g.Miss.CacheReadShareBasisPoints != 500 {
		t.Fatalf("miss share %v", g.Miss.CacheReadShareBasisPoints)
	}
	// routing reuse = hit/(hit+fallback)=2/3 -> 6667 bp ; bypass uses same denominator
	if g.RoutingReuseRateBasisPoints == nil || *g.RoutingReuseRateBasisPoints != 6667 {
		t.Fatalf("reuse %v", g.RoutingReuseRateBasisPoints)
	}
	if g.RoutingBypassRateBasisPoints == nil || *g.RoutingBypassRateBasisPoints != 3333 {
		t.Fatalf("bypass %v", g.RoutingBypassRateBasisPoints)
	}
	// cache delta hit-miss = 85.00pp -> 8500 bp? basis points here: 1pp=100bp => 8500
	if g.CacheReadDeltaBasisPoints == nil || *g.CacheReadDeltaBasisPoints != 8500 {
		t.Fatalf("cache delta %v want 8500", g.CacheReadDeltaBasisPoints)
	}
	// first response percentiles (request-level): hit samples {100,200} P50=150? nearest-rank: ceil(.5*2)=1 ->100. Document impl.
	// We assert p50 hit request = 100 (nearest-rank) and miss p95={1000,300} -> sorted [300,1000] ceil(.95*2)=2 ->1000
	if g.Hit.RequestFirstResponseP50Ms == nil || *g.Hit.RequestFirstResponseP50Ms != 100 {
		t.Fatalf("hit req p50 %v want 100", g.Hit.RequestFirstResponseP50Ms)
	}
	if g.Miss.RequestFirstResponseP95Ms == nil || *g.Miss.RequestFirstResponseP95Ms != 1000 {
		t.Fatalf("miss req p95 %v want 1000", g.Miss.RequestFirstResponseP95Ms)
	}
	// upstream final: hit {80,160} p50=80 ; fallback retried upstream {400} but request 5000 excluded from non-retried? fallback group is retried-only bucket
	if g.Hit.FinalAttemptFirstResponseP50Ms == nil || *g.Hit.FinalAttemptFirstResponseP50Ms != 80 {
		t.Fatalf("hit upstream p50 %v want 80", g.Hit.FinalAttemptFirstResponseP50Ms)
	}
	// cache net savings hit: uncached-equivalent input cost for total input 1000 per req at input rate vs actual.
	// Per hit req: totalInput=1000, actual input-side= unc*rate + read*rate + writes.
	// hit req1: equiv=1000*1 (nano per ??? use line amounts units) actual=100*1+900*(100/1000)=100+90=190 ; equiv=1000 ; saving=810 per req; x2 =1620 (in receipt amount units)
	if g.Hit.CacheNetSavingsNanoUSD == nil || *g.Hit.CacheNetSavingsNanoUSD != 1620 {
		t.Fatalf("hit net savings %v want 1620", g.Hit.CacheNetSavingsNanoUSD)
	}
	// miss req1: equiv=1000 actual=1000 saving0; req2: equiv1000 actual=900+10=910 saving90; total90
	if g.Miss.CacheNetSavingsNanoUSD == nil || *g.Miss.CacheNetSavingsNanoUSD != 90 {
		t.Fatalf("miss savings %v want 90", g.Miss.CacheNetSavingsNanoUSD)
	}
	// priced coverage: hit sample count priced=2 of 2; excluded bad not counted
	if g.Hit.PricedSampleCount != 2 {
		t.Fatalf("hit priced=%d", g.Hit.PricedSampleCount)
	}
}

func TestAffinityComparisonUnknownPriceExcludesCostOnly(t *testing.T) {
	// Receipt missing cache_read price (unpriced) -> token share still computed, net savings nil, priced count drops
	base := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	unpriced := affinitySample{
		Outcome: "hit", AttemptCount: 1, Stream: true, CompletedAtMS: base.UnixMilli(),
		ClientModel: "e", ChannelID: "openai", UpstreamModel: "gpt-test",
		Protocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion,
		Tokens: usage.Tokens{UncachedInput: 100, CacheRead: 900, Output: 10},
		Receipt: affinityReceipt("openai", "gpt-test", []pricing.ReceiptLine{
			affinityLine("input", 100, 1_000_000, 100),
			{Code: "cache_read", Quantity: 900, Multiplier: pricing.Multiplier{Numerator: 1, Denominator: 1}, State: pricing.ReceiptLineUnpriced},
			affinityLine("output", 10, 2_000_000, 20),
		}),
		UsageState: usage.StateComplete,
	}
	groups := buildAffinityComparisonGroups([]affinitySample{unpriced})
	if len(groups) != 1 || groups[0].HitCount != 1 {
		t.Fatalf("groups %+v", groups)
	}
	g := groups[0]
	if g.Hit.CacheNetSavingsNanoUSD != nil {
		t.Fatalf("savings should be nil when a positive component unpriced, got %d", *g.Hit.CacheNetSavingsNanoUSD)
	}
	if g.Hit.PricedSampleCount != 0 {
		t.Fatalf("priced=%d want 0", g.Hit.PricedSampleCount)
	}
	if g.Hit.CacheReadTokens != 900 {
		t.Fatalf("cacheReadTokens=%d want 900 (share still)", g.Hit.CacheReadTokens)
	}
	// zero samples -> no fake diff
	empty := buildAffinityComparisonGroups(nil)
	if len(empty) != 0 {
		t.Fatalf("empty groups %d", len(empty))
	}
}

func TestQueryUsageAffinityUsesFinalAttemptReceiptOnly(t *testing.T) {
	db := openRequestLogQueryDB(t)
	service := newRequestLogTestService(db)
	start := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	mkRow := func(id string, outcome string, attemptCount int, recTok usage.Tokens, attempts []models.RequestLogAttempt) models.RequestLog {
		return models.RequestLog{
			ID: id, CompletedAtMS: start.Add(time.Hour).UnixMilli(), AccessKeyID: 7,
			Protocol: string(protocol.OpenAICompletions), Operation: string(execution.OperationChatCompletion),
			ClientModel: "ext-model", UpstreamModel: "gpt-test", UpstreamReportedModel: "gpt-test",
			ModelConsistency: string(telemetry.ModelConsistencyMatch), Status: string(telemetry.RequestStatusSuccess), StatusCode: 200,
			Stream: true, DurationMs: 100, AttemptCount: attemptCount,
			AffinityOutcome: outcome,
			GroupID:         1, ChannelID: "openai", CredentialID: 2,
			UsageState: string(usage.StateComplete), CostState: string(pricing.CostStatePriced), PricingCompleteness: string(pricing.CompletenessComplete),
			UncachedInputTokens: recTok.UncachedInput, CacheReadTokens: recTok.CacheRead,
			CacheWrite5MTokens: recTok.CacheWrite5M, CacheWrite1HTokens: recTok.CacheWrite1H,
			CacheWriteUnknownTokens: recTok.CacheWriteUnknown, OutputTokens: recTok.Output,
			EstimatedCostNanoUSD: 999999, // request-level merged cost must be ignored
			AttemptRows:          attempts,
		}
	}
	att := func(seq int, cred uint, receipt *pricing.Receipt, finalFirst *int64) models.RequestLogAttempt {
		var receiptJSON []byte
		if receipt != nil {
			receiptJSON, _ = jsonMarshalReceipt(receipt)
		}
		return models.RequestLogAttempt{
			RequestID: idForSeq(seq), Sequence: seq, CompletedAtMS: start.Add(time.Hour).UnixMilli(),
			GroupID: 1, ChannelID: "openai", CredentialID: cred, Operation: string(execution.OperationChatCompletion),
			UpstreamModel: "gpt-test", StatusCode: 200, DurationMs: 50,
			FailureCategory: string(telemetry.FailureCategoryOK), Action: string(telemetry.ActionTerminate),
			PricingReceipt: receiptJSON, ProviderFirstResponseMs: finalFirst,
		}
	}
	// hit: single attempt, tokens from final receipt
	hitAtt := att(1, 2, affinityReceipt("openai", "gpt-test", fullLines(100, 900, 0, 0, 10)), iptr(80))
	hitAtt.RequestID = "00000000-0000-4000-8000-000000000101"
	hitRow := mkRow(hitAtt.RequestID, "hit", 1, usage.Tokens{UncachedInput: 555, CacheRead: 555, Output: 10}, []models.RequestLogAttempt{hitAtt})
	createRequestLogQueryRow(t, db, hitRow)

	// fallback: final attempt B receipt only; earlier attempt receipt must not leak; final cred=3
	fbA := att(1, 2, affinityReceipt("openai", "gpt-test", fullLines(10000, 0, 0, 0, 10)), iptr(9999))
	fbA.RequestID = "00000000-0000-4000-8000-000000000102"
	fbB := att(2, 3, affinityReceipt("openai", "gpt-test", fullLines(500, 500, 0, 0, 10)), iptr(400))
	fbB.RequestID = fbA.RequestID
	fbRow := mkRow(fbA.RequestID, "fallback", 2, usage.Tokens{UncachedInput: 1, CacheRead: 1, Output: 10}, []models.RequestLogAttempt{fbA, fbB})
	fbRow.CredentialID = 3
	createRequestLogQueryRow(t, db, fbRow)

	// history unknown (empty outcome) success with tokens -> excluded entirely
	histAtt := att(1, 2, affinityReceipt("openai", "gpt-test", fullLines(0, 1000, 0, 0, 10)), iptr(10))
	histAtt.RequestID = "00000000-0000-4000-8000-000000000103"
	histRow := mkRow(histAtt.RequestID, "", 1, usage.Tokens{UncachedInput: 0, CacheRead: 1000, Output: 10}, []models.RequestLogAttempt{histAtt})
	createRequestLogQueryRow(t, db, histRow)

	// failure request -> excluded
	failAtt := att(1, 2, affinityReceipt("openai", "gpt-test", fullLines(0, 1000, 0, 0, 10)), iptr(10))
	failAtt.RequestID = "00000000-0000-4000-8000-000000000104"
	failAtt.StatusCode = 500
	failRow := mkRow(failAtt.RequestID, "hit", 1, usage.Tokens{UncachedInput: 0, CacheRead: 1000, Output: 10}, []models.RequestLogAttempt{failAtt})
	failRow.Status = string(telemetry.RequestStatusError)
	failRow.StatusCode = 500
	createRequestLogQueryRow(t, db, failRow)

	service.now = func() time.Time { return start.Add(25 * time.Hour) }
	report, err := service.QueryUsage(context.Background(), UsageQuery{
		FromMS: start.UnixMilli(), ToMS: start.Add(24 * time.Hour).UnixMilli(), Granularity: UsageGranularityHour,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(report.AffinityComparison) != 1 {
		t.Fatalf("groups=%d want1 %+v", len(report.AffinityComparison), report.AffinityComparison)
	}
	g := report.AffinityComparison[0]
	if g.HitCount != 1 || g.FallbackCount != 1 || g.MissCount != 0 {
		t.Fatalf("counts hit=%d miss=%d fb=%d", g.HitCount, g.MissCount, g.FallbackCount)
	}
	// hit tokens from final receipt only: uncached 100 read 900 (not merged 555)
	if g.Hit.UncachedInputTokens != 100 || g.Hit.CacheReadTokens != 900 {
		t.Fatalf("hit tokens unc=%d read=%d", g.Hit.UncachedInputTokens, g.Hit.CacheReadTokens)
	}
	// fallback tokens from final attempt B: 500/500 (not A 10000/0)
	if g.Fallback.UncachedInputTokens != 500 || g.Fallback.CacheReadTokens != 500 {
		t.Fatalf("fb tokens unc=%d read=%d", g.Fallback.UncachedInputTokens, g.Fallback.CacheReadTokens)
	}
	// reuse = 1/(1+1)=5000bp
	if g.RoutingReuseRateBasisPoints == nil || *g.RoutingReuseRateBasisPoints != 5000 {
		t.Fatalf("reuse %v", g.RoutingReuseRateBasisPoints)
	}
	// upstream first response fallback = 400 (final attempt), hit=80
	if g.Fallback.FinalAttemptFirstResponseP50Ms == nil || *g.Fallback.FinalAttemptFirstResponseP50Ms != 400 {
		t.Fatalf("fb upstream p50 %v", g.Fallback.FinalAttemptFirstResponseP50Ms)
	}
	if !report.AffinityDetailRetained {
		t.Fatal("detail retained should be true when from >= retention cutoff (7d test service, now=real now may differ)")
	}
}

func TestQueryUsageAffinityRetentionExpired(t *testing.T) {
	db := openRequestLogQueryDB(t)
	service := newRequestLogTestService(db)
	start := time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC)
	service.now = func() time.Time { return start.Add(30 * 24 * time.Hour) }
	report, err := service.QueryUsage(context.Background(), UsageQuery{
		FromMS: start.UnixMilli(), ToMS: start.Add(24 * time.Hour).UnixMilli(), Granularity: UsageGranularityHour,
	})
	if err != nil {
		t.Fatal(err)
	}
	if report.AffinityDetailRetained {
		t.Fatal("old range beyond retention must report retained=false")
	}
	if len(report.AffinityComparison) != 0 {
		t.Fatalf("expired detail must yield no groups, got %d", len(report.AffinityComparison))
	}
}

func jsonMarshalReceipt(r *pricing.Receipt) ([]byte, error) { return json.Marshal(r) }
func idForSeq(seq int) string                               { return "00000000-0000-4000-8000-000000000100" }
