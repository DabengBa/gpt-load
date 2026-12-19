package pricing

import (
	"testing"

	"gpt-load/internal/usage"
)

func TestMatchPattern(t *testing.T) {
	t.Parallel()
	cases := []struct {
		pattern string
		value   string
		want    bool
	}{
		{"claude-sonnet-*", "claude-sonnet-4-20250514", true},
		{"CLAUDE-SONNET-*", "claude-sonnet-4", true},
		{"*deepseek-r1*", "siliconflow/DeepSeek-R1-0528", true},
		{"gpt-4?", "gpt-4o", true},
		{"gpt-4?", "gpt-4.1", false},
		{"gpt-4o*", "gpt-4o", true},
		{"exact-model", "exact-model", true},
		{"exact-model", "exact-model-2", false},
		{"*a*b*c*", "xxayybyyczz", true},
		{"*a*b*c*", "xxayyzz", false},
		{"***", "anything", true},
	}
	for _, tc := range cases {
		if got := MatchPattern(tc.pattern, tc.value); got != tc.want {
			t.Errorf("MatchPattern(%q, %q) = %v, want %v", tc.pattern, tc.value, got, tc.want)
		}
	}
}

func TestTablePatternPrecedenceAndQuote(t *testing.T) {
	t.Parallel()

	p := func(usd NanoUSD) Price { return Price{NanoUSDPerMillion: usd, Set: true} }
	table, err := NewTableWithPatterns(
		[]Rule{
			{
				Identity: Identity{ChannelID: "openai-compatible", ModelID: "claude-sonnet-4-exact"},
				Prices:   Prices{Input: p(9_000_000), Output: p(18_000_000)},
				IsManual: true,
			},
			{
				Identity: Identity{ChannelID: "openai-compatible", ModelID: "claude-sonnet-4-unpriced"},
				IsManual: true,
			},
			{
				Identity: Identity{ChannelID: "openai-compatible", ModelID: "claude-sonnet-4-pending"},
				IsManual: false,
			},
		},
		[]PatternRule{
			{ID: 1, ChannelID: "", Pattern: "claude-sonnet-*", Priority: 0, Prices: Prices{Input: p(3_000_000), Output: p(15_000_000)}},
			{ID: 2, ChannelID: "", Pattern: "claude-*", Priority: 10, Prices: Prices{Input: p(4_000_000), Output: p(12_000_000)}},
			{ID: 3, ChannelID: "openai-compatible", Pattern: "claude-sonnet-*", Priority: 0, Prices: Prices{Input: p(5_000_000), Output: p(20_000_000)}},
		},
	)
	if err != nil {
		t.Fatalf("NewTableWithPatterns() error = %v", err)
	}

	// Exact manual price wins over pattern rules.
	rule, matched, ok := table.LookupWithMatch(Identity{ChannelID: "openai-compatible", ModelID: "claude-sonnet-4-exact"})
	if !ok || matched != "" || rule.Prices.Input.NanoUSDPerMillion != 9_000_000 {
		t.Fatalf("exact rule = (%v, %q, %v), want 9000000 exact", ok, matched, rule.Prices.Input.NanoUSDPerMillion)
	}

	// Explicit manual unpriced row blocks wildcard fallback.
	unpricedRule, matched, ok := table.LookupWithMatch(Identity{ChannelID: "openai-compatible", ModelID: "claude-sonnet-4-unpriced"})
	if !ok || matched != "" || hasSetPrice(unpricedRule.Prices) {
		t.Fatalf("manual unpriced rule = (%v, %q, %+v), want exact empty", ok, matched, unpricedRule.Prices)
	}

	// Pending empty placeholder falls through to channel-specific pattern rule.
	pendingRule, matched, ok := table.LookupWithMatch(Identity{ChannelID: "openai-compatible", ModelID: "claude-sonnet-4-pending"})
	if !ok || matched != "claude-sonnet-*" || pendingRule.Prices.Input.NanoUSDPerMillion != 5_000_000 {
		t.Fatalf("pending rule = (%v, %q, %v), want channel pattern 5000000", ok, matched, pendingRule.Prices.Input.NanoUSDPerMillion)
	}

	// On another channel, higher priority global rule beats higher specificity lower priority.
	otherRule, matched, ok := table.LookupWithMatch(Identity{ChannelID: "anthropic", ModelID: "claude-sonnet-4-new"})
	if !ok || matched != "claude-*" || otherRule.Prices.Input.NanoUSDPerMillion != 4_000_000 {
		t.Fatalf("other channel rule = (%v, %q, %v), want priority-10 global 4000000", ok, matched, otherRule.Prices.Input.NanoUSDPerMillion)
	}

	// Quote produces a valid v7 receipt carrying the actual billed identity.
	quote, receipt := table.QuoteForModeWithReceipt(
		Identity{ChannelID: "openai-compatible", ModelID: "claude-sonnet-4-new"},
		usage.Result{State: usage.StateComplete, Tokens: usage.Tokens{UncachedInput: 1_000_000, Output: 1_000_000}},
		ModeStandard,
	)
	if quote.State != CostStatePriced || quote.EstimatedCostNanoUSD != 25_000_000 {
		t.Fatalf("quote = %+v, want priced 25000000", quote)
	}
	if receipt == nil {
		t.Fatalf("expected receipt")
	}
	if err := ValidateReceipt(*receipt); err != nil {
		t.Fatalf("ValidateReceipt() error = %v", err)
	}
	if receipt.Rule.ChannelID != "openai-compatible" || receipt.Rule.ModelID != "claude-sonnet-4-new" {
		t.Fatalf("receipt rule = %+v", receipt.Rule)
	}
}
