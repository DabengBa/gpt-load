package control

import (
	"testing"

	"gpt-load/internal/catalog"
	"gpt-load/internal/channel"
	"gpt-load/internal/pricing"
	"gpt-load/internal/storage/models"
)

func TestModelPriceRulesCRUDPreviewAndMultiKeywordSearch(t *testing.T) {
	t.Parallel()
	fixture := newServiceFixture(t)
	fixture.catalogRuntime.Publish(&catalog.Snapshot{
		Providers: map[string]catalog.Provider{
			"anthropic": {
				ID:   "anthropic",
				Name: "Anthropic",
				Models: map[string]catalog.Model{
					"claude-sonnet-4-20250514": {
						ID:   "claude-sonnet-4-20250514",
						Name: "Claude Sonnet 4",
						Cost: &catalog.ModelCost{
							Prices: pricing.Prices{
								Input:     pricing.Price{NanoUSDPerMillion: 3_000_000_000, Set: true},
								Output:    pricing.Price{NanoUSDPerMillion: 15_000_000_000, Set: true},
								CacheRead: pricing.Price{NanoUSDPerMillion: 300_000_000, Set: true},
							},
						},
					},
				},
			},
		},
	})

	createPriceTestGroup(t, fixture.db, models.Group{
		Name:      "relay",
		ChannelID: string(channel.OpenAICompatible),
		Params:    models.JSON(`{"base_url":"https://relay.example/v1"}`),
		Models:    models.JSON(`[{"id":"claude-sonnet-4-custom","alias":"sonnet"}]`),
		Overrides: models.JSON(`{}`),
		Enabled:   true,
	})
	mustEnsureInitialPrices(t, fixture)

	// Multi-keyword search on ListModelPrices matches channel name + model keyword.
	listed, err := fixture.service.ListModelPrices(t.Context(), ModelPriceListQuery{
		Usage:    ModelPriceUsageAll,
		Status:   ModelPriceStatusAll,
		Search:   "compatible sonnet",
		Page:     1,
		PageSize: 20,
	})
	if err != nil {
		t.Fatalf("ListModelPrices() error = %v", err)
	}
	if len(listed.Items) != 1 || listed.Items[0].ModelID != "claude-sonnet-4-custom" {
		t.Fatalf("ListModelPrices(compatible sonnet) = %#v", listed.Items)
	}

	// Catalog search finds models.dev entries by multiple keywords.
	catalogResp, err := fixture.service.SearchModelPriceCatalog(t.Context(), "anthropic sonnet", 10)
	if err != nil {
		t.Fatalf("SearchModelPriceCatalog() error = %v", err)
	}
	if len(catalogResp.Items) != 1 || catalogResp.Items[0].ModelID != "claude-sonnet-4-20250514" {
		t.Fatalf("SearchModelPriceCatalog() = %#v", catalogResp.Items)
	}
	if catalogResp.Items[0].Prices.Input == nil || *catalogResp.Items[0].Prices.Input != "3" {
		t.Fatalf("catalog input price = %v, want 3", catalogResp.Items[0].Prices.Input)
	}

	// Create a wildcard rule and verify runtime table + preview match pending exact row.
	inPrice := int64(3_000_000_000)
	outPrice := int64(15_000_000_000)
	created, err := fixture.service.CreateModelPriceRule(t.Context(), ModelPriceRuleUpsertRequest{
		ChannelID: "",
		Pattern:   "claude-sonnet-*",
		Priority:  5,
		Input:     nullableDecimal{present: true, nanoUSD: &inPrice},
		Output:    nullableDecimal{present: true, nanoUSD: &outPrice},
	})
	if err != nil {
		t.Fatalf("CreateModelPriceRule() error = %v", err)
	}
	if created.ID == 0 || created.Pattern != "claude-sonnet-*" {
		t.Fatalf("created rule = %#v", created)
	}

	// Duplicate case-insensitive rule must be rejected.
	if _, err := fixture.service.CreateModelPriceRule(t.Context(), ModelPriceRuleUpsertRequest{
		ChannelID: "",
		Pattern:   "CLAUDE-SONNET-*",
		Priority:  1,
		Input:     nullableDecimal{present: true, nanoUSD: &inPrice},
	}); err == nil {
		t.Fatalf("expected duplicate pattern rule error")
	}

	preview, err := fixture.service.PreviewModelPriceMatch(t.Context(), ModelPriceMatchPreviewRequest{
		ChannelID: string(channel.OpenAICompatible),
		ModelID:   "claude-sonnet-4-custom",
	})
	if err != nil {
		t.Fatalf("PreviewModelPriceMatch() error = %v", err)
	}
	if preview.MatchKind != "pattern" || preview.MatchedPattern == nil || *preview.MatchedPattern != "claude-sonnet-*" {
		t.Fatalf("preview = %#v, want pattern claude-sonnet-*", preview)
	}

	// Delete rule and confirm unmatched preview.
	if err := fixture.service.DeleteModelPriceRule(t.Context(), created.ID); err != nil {
		t.Fatalf("DeleteModelPriceRule() error = %v", err)
	}
	afterDelete, err := fixture.service.PreviewModelPriceMatch(t.Context(), ModelPriceMatchPreviewRequest{
		ChannelID: string(channel.OpenAICompatible),
		ModelID:   "claude-sonnet-4-custom",
	})
	if err != nil {
		t.Fatalf("PreviewModelPriceMatch(after delete) error = %v", err)
	}
	if afterDelete.MatchKind != "none" {
		t.Fatalf("after delete preview = %#v, want none", afterDelete)
	}
}
