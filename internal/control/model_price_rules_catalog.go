package control

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"

	"gorm.io/gorm"

	"gpt-load/internal/catalog"
	"gpt-load/internal/channel"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/pricing"
	"gpt-load/internal/storage/models"
)

type scoredCatalogCandidate struct {
	score int
	item  ModelPriceCatalogCandidateDTO
}

func (s *Service) SearchModelPriceCatalog(
	ctx context.Context,
	query string,
	limit int,
) (ModelPriceCatalogSearchResponse, error) {
	query = strings.TrimSpace(query)
	if utf8.RuneCountInString(query) > maxModelPriceSearchRunes {
		return ModelPriceCatalogSearchResponse{}, app_errors.ErrValidation
	}
	if limit <= 0 {
		limit = defaultCatalogSearchLimit
	}
	if limit > maxCatalogSearchLimit {
		limit = maxCatalogSearchLimit
	}
	if ctx == nil {
		ctx = context.Background()
	}

	s.writeMu.RLock()
	defer s.writeMu.RUnlock()
	var catalogSnapshot *catalog.Snapshot
	if s.catalogRuntime != nil {
		catalogSnapshot = s.catalogRuntime.Load()
	}
	var rows []models.ModelPrice
	if err := s.withReadSnapshot(ctx, func(tx *gorm.DB) error {
		return tx.Order("id ASC").Find(&rows).Error
	}); err != nil {
		return ModelPriceCatalogSearchResponse{}, fmt.Errorf("load model prices for catalog search: %w", app_errors.ParseDBError(err))
	}

	candidates := make([]scoredCatalogCandidate, 0, limit*2)
	seen := make(map[string]struct{}, len(rows))
	for _, row := range rows {
		if !modelPriceHasConfiguredValue(row) {
			continue
		}
		rule, err := persistedPriceRule(row)
		if err != nil {
			continue
		}
		descriptor, ok := channel.BuiltInMetadata(channel.ID(row.ChannelID))
		channelName := row.ChannelID
		if ok && strings.TrimSpace(descriptor.Name) != "" {
			channelName = descriptor.Name
		}
		if !collectionMatchesKeywords(query, row.ModelID, row.ChannelID, channelName) {
			continue
		}
		key := "model_price\x00" + row.ChannelID + "\x00" + strings.ToLower(row.ModelID)
		if _, exists := seen[key]; exists {
			continue
		}
		seen[key] = struct{}{}
		chID := row.ChannelID
		candidates = append(candidates, scoredCatalogCandidate{
			score: catalogMatchScore(query, row.ModelID, true),
			item: ModelPriceCatalogCandidateDTO{
				Source:        "model_price",
				ProviderID:    row.ChannelID,
				ProviderName:  channelName,
				ChannelID:     &chID,
				ModelID:       row.ModelID,
				ModelName:     row.ModelID,
				Prices:        projectPriceSlots(rule.Prices),
				ContextTiers:  projectContextPriceTiers(rule.ContextTiers),
				ModeSchedules: projectModeSchedules(rule.ModeSchedules),
			},
		})
	}

	if catalogSnapshot != nil {
		for _, providerID := range catalogProviderLookupOrder(catalogSnapshot) {
			provider, exists := catalogSnapshot.Providers[providerID]
			if !exists {
				continue
			}
			for _, model := range provider.Models {
				if model.Cost == nil {
					continue
				}
				if !collectionMatchesKeywords(query, model.ID, model.Name, provider.ID, provider.Name) {
					continue
				}
				key := "catalog\x00" + provider.ID + "\x00" + strings.ToLower(model.ID)
				if _, dup := seen[key]; dup {
					continue
				}
				seen[key] = struct{}{}
				modeSchedules := make(map[pricing.Mode]ModelPriceScheduleDTO, len(model.Cost.ModePrices))
				for mode, prices := range model.Cost.ModePrices {
					modeSchedules[mode] = ModelPriceScheduleDTO{
						Prices:       projectPriceSlots(prices),
						ContextTiers: []ModelPriceContextTierDTO{},
					}
				}
				candidates = append(candidates, scoredCatalogCandidate{
					score: catalogMatchScore(query, model.ID, false),
					item: ModelPriceCatalogCandidateDTO{
						Source:        "catalog",
						ProviderID:    provider.ID,
						ProviderName:  provider.Name,
						ChannelID:     nil,
						ModelID:       model.ID,
						ModelName:     model.Name,
						Prices:        projectPriceSlots(model.Cost.Prices),
						ContextTiers:  projectContextPriceTiers(model.Cost.ContextTiers),
						ModeSchedules: modeSchedules,
					},
				})
			}
		}
	}

	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].score != candidates[j].score {
			return candidates[i].score < candidates[j].score
		}
		if candidates[i].item.ModelID != candidates[j].item.ModelID {
			return candidates[i].item.ModelID < candidates[j].item.ModelID
		}
		if candidates[i].item.Source != candidates[j].item.Source {
			return candidates[i].item.Source == "model_price"
		}
		return candidates[i].item.ProviderID < candidates[j].item.ProviderID
	})
	if len(candidates) > limit {
		candidates = candidates[:limit]
	}
	items := make([]ModelPriceCatalogCandidateDTO, len(candidates))
	for i, candidate := range candidates {
		items[i] = candidate.item
	}
	return ModelPriceCatalogSearchResponse{Items: items}, nil
}

func catalogMatchScore(query, modelID string, configured bool) int {
	base := 1
	if configured {
		base = 0
	}
	if query == "" {
		return base
	}
	lowerModel := strings.ToLower(modelID)
	lowerQuery := strings.ToLower(strings.TrimSpace(query))
	switch {
	case lowerModel == lowerQuery:
		return base
	case strings.HasPrefix(lowerModel, lowerQuery):
		return base + 2
	case strings.Contains(lowerModel, lowerQuery):
		return base + 4
	default:
		return base + 6
	}
}
