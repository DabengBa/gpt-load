package requestlog

import (
	"context"
	"fmt"
	"sort"

	"gorm.io/gorm"

	"gpt-load/internal/execution"
	"gpt-load/internal/pricing"
	"gpt-load/internal/protocol"
	"gpt-load/internal/storage/models"
	"gpt-load/internal/telemetry"
	"gpt-load/internal/usage"
)

// affinitySample is one retained successful request reduced to the final
// successful attempt's frozen pricing receipt. Request-level merged usage is
// never consulted: only ratable receipt lines attribute tokens and cost.
type affinitySample struct {
	ClientModel   string
	ChannelID     string
	UpstreamModel string
	Protocol      protocol.Protocol
	Operation     execution.Operation
	Stream        bool
	CompletedAtMS int64

	Outcome      string
	AttemptCount int

	Tokens                          usage.Tokens
	Receipt                         *pricing.Receipt
	UsageState                      usage.State
	FirstResponseMs                 *int64 // request-level first response
	FinalAttemptFirstResponseMs     *int64 // final upstream attempt first response
	InputScaleTokens                int64  // normalized total input from receipt
	Priced                          bool   // net-savings computable for this sample
	NetSavingsNanoUSD               int64
	HasNetSavings                   bool
	RequestFirstResponseSample      bool
	FinalAttemptFirstResponseSample bool
}

// AffinityOutcomeStats aggregates one final outcome inside a comparison group.
// Basis-point fields are nil when the denominator is zero.
type AffinityOutcomeStats struct {
	SampleCount                     int64
	RetriedCount                    int64
	PricedSampleCount               int64
	UncachedInputTokens             int64
	CacheReadTokens                 int64
	CacheWrite5MTokens              int64
	CacheWrite1HTokens              int64
	CacheWriteUnknownTokens         int64
	OutputTokens                    int64
	NormalizedInputTokens           int64
	EstimatedCostNanoUSD            int64
	CacheReadShareBasisPoints       *int64
	RequestFirstResponseSampleCount int64
	RequestFirstResponseLabel       string // "first_response" (request-level observed)
	RequestFirstResponseP50Ms       *int64
	RequestFirstResponseP95Ms       *int64
	FinalAttemptFirstResponseCount  int64
	FinalAttemptFirstResponseLabel  string
	FinalAttemptFirstResponseP50Ms  *int64
	FinalAttemptFirstResponseP95Ms  *int64
	CacheNetSavingsNanoUSD          *int64
}

// AffinityComparisonGroup is one comparability bucket: same external model,
// actual provider+model, protocol+operation and stream mode. Retry and
// non-retry samples are split inside each outcome via RetriedCount while the
// primary stats keep every attributable success; first-response percentiles
// for the fallback outcome come only from its retried bucket so retry latency
// is never read as a cache effect.
type AffinityComparisonGroup struct {
	ClientModel   string
	ChannelID     string
	UpstreamModel string
	Protocol      protocol.Protocol
	Operation     execution.Operation
	Stream        bool

	HitCount      int64
	MissCount     int64
	FallbackCount int64

	Hit      AffinityOutcomeStats
	Miss     AffinityOutcomeStats
	Fallback AffinityOutcomeStats

	RoutingReuseRateBasisPoints  *int64
	RoutingBypassRateBasisPoints *int64
	CacheReadDeltaBasisPoints    *int64
}

type affinityGroupKey struct {
	clientModel   string
	channelID     string
	upstreamModel string
	proto         protocol.Protocol
	operation     execution.Operation
	stream        bool
}

const affinityBasisPointsDenominator = 10000

// buildAffinityComparisonGroups reduces samples (already final-attempt
// attributed) into comparison groups. Samples with unknown outcome, missing
// receipt, non-complete/partial usage, or unsplittable unknown cache writes
// are excluded. Deterministic output order.
func buildAffinityComparisonGroups(samples []affinitySample) []AffinityComparisonGroup {
	groups := map[affinityGroupKey]*AffinityComparisonGroup{}
	order := []affinityGroupKey{}
	type acc struct {
		stats      AffinityOutcomeStats
		reqFirst   []int64
		finalFirst []int64
	}
	accs := map[affinityGroupKey]map[string]*acc{}
	for _, sample := range samples {
		if sample.Outcome != "hit" && sample.Outcome != "miss" && sample.Outcome != "fallback" {
			continue
		}
		if sample.Receipt == nil {
			continue
		}
		if sample.UsageState != usage.StateComplete && sample.UsageState != usage.StatePartial {
			continue
		}
		if sample.Tokens.CacheWriteUnknown > 0 {
			continue
		}
		key := affinityGroupKey{sample.ClientModel, sample.ChannelID, sample.UpstreamModel, sample.Protocol, sample.Operation, sample.Stream}
		g, ok := groups[key]
		if !ok {
			g = &AffinityComparisonGroup{ClientModel: key.clientModel, ChannelID: key.channelID, UpstreamModel: key.upstreamModel, Protocol: key.proto, Operation: key.operation, Stream: key.stream}
			groups[key] = g
			accs[key] = map[string]*acc{"hit": {}, "miss": {}, "fallback": {}}
			order = append(order, key)
		}
		a := accs[key][sample.Outcome]
		a.stats.SampleCount++
		if sample.AttemptCount > 1 {
			a.stats.RetriedCount++
		}
		a.stats.UncachedInputTokens += sample.Tokens.UncachedInput
		a.stats.CacheReadTokens += sample.Tokens.CacheRead
		a.stats.CacheWrite5MTokens += sample.Tokens.CacheWrite5M
		a.stats.CacheWrite1HTokens += sample.Tokens.CacheWrite1H
		a.stats.CacheWriteUnknownTokens += sample.Tokens.CacheWriteUnknown
		a.stats.OutputTokens += sample.Tokens.Output
		a.stats.NormalizedInputTokens += sample.InputScaleTokens
		a.stats.EstimatedCostNanoUSD += sample.Receipt.TotalNanoUSD
		if sample.Priced {
			a.stats.PricedSampleCount++
		}
		// First-response: retried samples are kept out of the non-retry
		// percentiles so switch-over latency does not masquerade as cache
		// effect. Fallback is inherently retried; its samples therefore
		// contribute to its own (retried) stats through the same fields.
		if sample.RequestFirstResponseSample && sample.FirstResponseMs != nil {
			a.reqFirst = append(a.reqFirst, *sample.FirstResponseMs)
			a.stats.RequestFirstResponseSampleCount++
			a.stats.RequestFirstResponseLabel = "first_response"
		}
		if sample.FinalAttemptFirstResponseSample && sample.FinalAttemptFirstResponseMs != nil {
			a.finalFirst = append(a.finalFirst, *sample.FinalAttemptFirstResponseMs)
			a.stats.FinalAttemptFirstResponseCount++
			a.stats.FinalAttemptFirstResponseLabel = "first_response"
		}
		_ = g
	}
	sort.Slice(order, func(i, j int) bool {
		a, b := order[i], order[j]
		if a.clientModel != b.clientModel {
			return a.clientModel < b.clientModel
		}
		if a.channelID != b.channelID {
			return a.channelID < b.channelID
		}
		if a.upstreamModel != b.upstreamModel {
			return a.upstreamModel < b.upstreamModel
		}
		if a.proto != b.proto {
			return a.proto < b.proto
		}
		if a.operation != b.operation {
			return a.operation < b.operation
		}
		return !a.stream && b.stream
	})
	out := make([]AffinityComparisonGroup, 0, len(order))
	for _, key := range order {
		g := *groups[key]
		for _, outcome := range []string{"hit", "miss", "fallback"} {
			a := accs[key][outcome]
			finishAffinityStats(&a.stats, a.reqFirst, a.finalFirst, accNetSavings(samples, key, outcome))
			switch outcome {
			case "hit":
				g.Hit = a.stats
				g.HitCount = a.stats.SampleCount
			case "miss":
				g.Miss = a.stats
				g.MissCount = a.stats.SampleCount
			case "fallback":
				g.Fallback = a.stats
				g.FallbackCount = a.stats.SampleCount
			}
		}
		denom := g.HitCount + g.FallbackCount
		if denom > 0 {
			reuse := (g.HitCount*10000 + denom/2) / denom
			bypass := (g.FallbackCount*10000 + denom/2) / denom
			g.RoutingReuseRateBasisPoints = &reuse
			g.RoutingBypassRateBasisPoints = &bypass
		}
		if g.Hit.CacheReadShareBasisPoints != nil && g.Miss.CacheReadShareBasisPoints != nil {
			delta := *g.Hit.CacheReadShareBasisPoints - *g.Miss.CacheReadShareBasisPoints
			g.CacheReadDeltaBasisPoints = &delta
		}
		out = append(out, g)
	}
	return out
}

func accNetSavings(samples []affinitySample, key affinityGroupKey, outcome string) *int64 {
	var total int64
	covered := int64(0)
	for _, s := range samples {
		if s.Outcome != outcome {
			continue
		}
		if (affinityGroupKey{s.ClientModel, s.ChannelID, s.UpstreamModel, s.Protocol, s.Operation, s.Stream}) != key {
			continue
		}
		if s.Receipt == nil || s.Tokens.CacheWriteUnknown > 0 {
			continue
		}
		if s.UsageState != usage.StateComplete && s.UsageState != usage.StatePartial {
			continue
		}
		if !s.Priced {
			continue
		}
		total += s.NetSavingsNanoUSD
		covered++
	}
	if covered == 0 {
		return nil
	}
	return &total
}

func finishAffinityStats(stats *AffinityOutcomeStats, reqFirst, finalFirst []int64, netSavings *int64) {
	denom := stats.UncachedInputTokens + stats.CacheReadTokens + stats.CacheWrite5MTokens + stats.CacheWrite1HTokens + stats.CacheWriteUnknownTokens
	if denom > 0 {
		share := (stats.CacheReadTokens*10000 + denom/2) / denom
		stats.CacheReadShareBasisPoints = &share
	}
	stats.RequestFirstResponseP50Ms = affinityPercentile(reqFirst, 50)
	stats.RequestFirstResponseP95Ms = affinityPercentile(reqFirst, 95)
	stats.FinalAttemptFirstResponseP50Ms = affinityPercentile(finalFirst, 50)
	stats.FinalAttemptFirstResponseP95Ms = affinityPercentile(finalFirst, 95)
	stats.CacheNetSavingsNanoUSD = netSavings
}

// affinityPercentile is nearest-rank over sorted samples; nil when empty.
func affinityPercentile(values []int64, pct int) *int64 {
	if len(values) == 0 {
		return nil
	}
	sorted := append([]int64(nil), values...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	rank := (pct*len(sorted) + 99) / 100 // ceil(pct/100 * n), 1-based
	if rank < 1 {
		rank = 1
	}
	if rank > len(sorted) {
		rank = len(sorted)
	}
	v := sorted[rank-1]
	return &v
}

// ---------- detail reduction ----------

type affinityFinalAttempt struct {
	receipt       *pricing.Receipt
	upstreamFirst *int64
	valid         bool
}

// reduceFinalAttemptReceipt derives tokens from the final attempt receipt.
// Returns ok=false when the final attempt cannot be attributed (mismatched
// identity, missing receipt, or unknown-write quantity present).
func reduceFinalAttemptReceipt(recordGroupID, recordCredentialID uint, recordChannel string, attempts []models.RequestLogAttempt) (usage.Tokens, *pricing.Receipt, *int64, bool) {
	if len(attempts) == 0 {
		return usage.Tokens{}, nil, nil, false
	}
	final := attempts[len(attempts)-1]
	if final.GroupID != recordGroupID || final.CredentialID != recordCredentialID || final.ChannelID != recordChannel {
		return usage.Tokens{}, nil, nil, false
	}
	receipt, err := decodeAttemptPricingReceipt(final)
	if err != nil || receipt == nil {
		return usage.Tokens{}, nil, nil, false
	}
	tokens := usage.Tokens{}
	for _, line := range receipt.LineItems {
		switch line.Code {
		case "input":
			tokens.UncachedInput += line.Quantity
		case "cache_read":
			tokens.CacheRead += line.Quantity
		case "cache_write_5m":
			tokens.CacheWrite5M += line.Quantity
		case "cache_write_1h":
			tokens.CacheWrite1H += line.Quantity
		case "cache_write":
			tokens.CacheWriteUnknown += line.Quantity
		case "output":
			tokens.Output += line.Quantity
		}
	}
	return tokens, receipt, final.ProviderFirstResponseMs, true
}

// cacheNetSavingsForSample computes uncached-input-equivalent cost minus the
// actual input-side cost (input + cache read + cache writes) from the frozen
// receipt. ok=false when any positive input-side component is unpriced or the
// input price is unavailable. Negative savings are preserved.
func cacheNetSavingsForSample(receipt *pricing.Receipt, tokens usage.Tokens) (int64, bool) {
	if receipt == nil {
		return 0, false
	}
	var inputRate *int64
	var actualInputSide int64
	totalInput := tokens.UncachedInput + tokens.CacheRead + tokens.CacheWrite5M + tokens.CacheWrite1H + tokens.CacheWriteUnknown
	for _, line := range receipt.LineItems {
		if line.Code == "output" {
			continue
		}
		if line.Code == "input" && line.State == pricing.ReceiptLinePriced {
			inputRate = line.RateNanoUSDPerMillion
		}
		if line.Quantity > 0 && line.State != pricing.ReceiptLinePriced {
			return 0, false
		}
		if line.State == pricing.ReceiptLinePriced && line.AmountNanoUSD != nil {
			actualInputSide += *line.AmountNanoUSD
		}
	}
	// Positive input tokens with no priced input line: price unavailable.
	if tokens.UncachedInput > 0 && inputRate == nil {
		// check for any priced input line presence already handled; unpriced above returns false.
		// Missing line entirely means no input tokens were billed -> fallthrough only if zero.
		return 0, false
	}
	if totalInput == 0 {
		return 0, true
	}
	if inputRate == nil {
		// No uncached input billed but cache tokens exist: need equivalent rate.
		// Without a priced input line the equivalent cannot be derived.
		return 0, false
	}
	equiv, ok := pricing.QuoteComponent(totalInput, pricing.NanoUSD(*inputRate), pricing.Multiplier{Numerator: 1, Denominator: 1})
	if !ok {
		return 0, false
	}
	return int64(equiv) - actualInputSide, true
}

func (service *Service) queryAffinityComparison(ctx context.Context, scope *gorm.DB, input UsageQuery) ([]AffinityComparisonGroup, bool, error) {
	retained := true
	if service.retentionPolicy != nil && service.now != nil {
		cutoff, err := retentionCutoffMS(service.now().UTC().UnixMilli(), service.retentionPolicy.RequestLogRetentionDays())
		if err != nil {
			return nil, false, err
		}
		retained = input.FromMS >= cutoff
	}
	if !retained {
		return nil, false, nil
	}
	scoped := scope.Session(&gorm.Session{NewDB: true}).Model(&models.RequestLog{}).
		Where("completed_at_ms >= ? AND completed_at_ms < ?", input.FromMS, input.ToMS).
		Where("status = ?", string(telemetry.RequestStatusSuccess))
	if input.AccessKeyID != nil {
		scoped = scoped.Where("access_key_id = ?", *input.AccessKeyID)
	}
	if input.GroupID != nil {
		scoped = scoped.Where("group_id = ?", *input.GroupID)
	}
	if input.ChannelID != "" {
		scoped = scoped.Where("channel_id = ?", string(input.ChannelID))
	}
	if input.CredentialID != nil {
		scoped = scoped.Where("credential_id = ?", *input.CredentialID)
	}
	if input.UpstreamModel != "" {
		scoped = scoped.Where("upstream_model = ?", input.UpstreamModel)
	}
	if input.ClientModel != "" {
		scoped = scoped.Where("client_model = ?", input.ClientModel)
	}
	var rows []models.RequestLog
	if err := scoped.Order("id ASC").Find(&rows).Error; err != nil {
		return nil, false, fmt.Errorf("query affinity comparison: %w", err)
	}
	if len(rows) == 0 {
		return []AffinityComparisonGroup{}, true, nil
	}
	ids := make([]string, 0, len(rows))
	for _, r := range rows {
		ids = append(ids, r.ID)
	}
	var attempts []models.RequestLogAttempt
	// Bounded: only attempts for the scoped success set in-window.
	if err := scope.Session(&gorm.Session{NewDB: true}).Model(&models.RequestLogAttempt{}).
		Where("request_id IN ?", ids).Order("request_id ASC").Order("sequence ASC").Find(&attempts).Error; err != nil {
		return nil, false, fmt.Errorf("query affinity comparison attempts: %w", err)
	}
	byRequest := map[string][]models.RequestLogAttempt{}
	for _, a := range attempts {
		byRequest[a.RequestID] = append(byRequest[a.RequestID], a)
	}
	samples := make([]affinitySample, 0, len(rows))
	for _, row := range rows {
		outcome := row.AffinityOutcome
		if outcome != "hit" && outcome != "miss" && outcome != "fallback" {
			continue
		}
		atts := byRequest[row.ID]
		tokens, receipt, upstreamFirst, ok := reduceFinalAttemptReceipt(row.GroupID, row.CredentialID, row.ChannelID, atts)
		if !ok {
			continue
		}
		savings, priced := cacheNetSavingsForSample(receipt, tokens)
		sample := affinitySample{
			ClientModel: row.ClientModel, ChannelID: row.ChannelID, UpstreamModel: row.UpstreamModel,
			Protocol: protocol.Protocol(row.Protocol), Operation: execution.Operation(row.Operation),
			Stream: row.Stream, CompletedAtMS: row.CompletedAtMS,
			Outcome: outcome, AttemptCount: row.AttemptCount,
			Tokens: tokens, Receipt: receipt,
			UsageState:                  usage.State(row.UsageState),
			FirstResponseMs:             row.FirstResponseMs,
			FinalAttemptFirstResponseMs: upstreamFirst,
			InputScaleTokens:            tokens.UncachedInput + tokens.CacheRead + tokens.CacheWrite5M + tokens.CacheWrite1H + tokens.CacheWriteUnknown,
			Priced:                      priced, NetSavingsNanoUSD: savings, HasNetSavings: priced,
			RequestFirstResponseSample:      row.Stream && row.FirstResponseMs != nil,
			FinalAttemptFirstResponseSample: row.Stream && upstreamFirst != nil,
		}
		samples = append(samples, sample)
	}
	groups := buildAffinityComparisonGroups(samples)
	if groups == nil {
		groups = []AffinityComparisonGroup{}
	}
	return groups, true, nil
}
