package control

import (
	"context"
	"fmt"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/gin-gonic/gin"
	"gorm.io/gorm"

	"gpt-load/internal/catalog"
	"gpt-load/internal/channel"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/response"
	"gpt-load/internal/pricing"
	"gpt-load/internal/storage/models"
)

const (
	defaultCatalogSearchLimit = 20
	maxCatalogSearchLimit     = 50
)

type ModelPriceCatalogCandidateDTO struct {
	Source        string                                 `json:"source"`
	ProviderID    string                                 `json:"provider_id"`
	ProviderName  string                                 `json:"provider_name"`
	ChannelID     *string                                `json:"channel_id"`
	ModelID       string                                 `json:"model_id"`
	ModelName     string                                 `json:"model_name"`
	Prices        PriceSlotsDTO                          `json:"prices"`
	ContextTiers  []ModelPriceContextTierDTO             `json:"context_tiers"`
	ModeSchedules map[pricing.Mode]ModelPriceScheduleDTO `json:"mode_schedules"`
}

type ModelPriceCatalogSearchResponse struct {
	Items []ModelPriceCatalogCandidateDTO `json:"items"`
}

type ModelPriceRuleDTO struct {
	ID            uint                                   `json:"id"`
	ChannelID     string                                 `json:"channel_id"`
	ChannelName   string                                 `json:"channel_name"`
	Pattern       string                                 `json:"pattern"`
	Priority      int                                    `json:"priority"`
	Prices        PriceSlotsDTO                          `json:"prices"`
	ContextTiers  []ModelPriceContextTierDTO             `json:"context_tiers"`
	ModeSchedules map[pricing.Mode]ModelPriceScheduleDTO `json:"mode_schedules"`
	UpdatedAtMS   int64                                  `json:"updated_at_ms"`
}

type ModelPriceRuleListResponse struct {
	Items []ModelPriceRuleDTO `json:"items"`
}

type ModelPriceRuleUpsertRequest struct {
	ChannelID     string                         `json:"channel_id"`
	Pattern       string                         `json:"pattern"`
	Priority      int                            `json:"priority"`
	Input         nullableDecimal                `json:"input"`
	Output        nullableDecimal                `json:"output"`
	CacheRead     nullableDecimal                `json:"cache_read"`
	CacheWrite    nullableDecimal                `json:"cache_write"`
	ContextTiers  modelPriceTierListField        `json:"context_tiers"`
	ModeSchedules modelPriceModeScheduleMapField `json:"mode_schedules"`
}

type ModelPriceMatchPreviewRequest struct {
	ChannelID string `json:"channel_id"`
	ModelID   string `json:"model_id"`
}

type ModelPriceMatchPreviewResponse struct {
	MatchKind      string                                 `json:"match_kind"`
	MatchedPattern *string                                `json:"matched_pattern"`
	MatchedRuleID  *uint                                  `json:"matched_rule_id"`
	Prices         *PriceSlotsDTO                         `json:"prices"`
	ContextTiers   []ModelPriceContextTierDTO             `json:"context_tiers"`
	ModeSchedules  map[pricing.Mode]ModelPriceScheduleDTO `json:"mode_schedules"`
}

func (request ModelPriceRuleUpsertRequest) validate() error {
	if request.ChannelID != "" {
		if descriptor, ok := channel.BuiltInMetadata(channel.ID(request.ChannelID)); !ok || strings.TrimSpace(descriptor.Name) == "" {
			return fmt.Errorf("unknown channel_id %q: %w", request.ChannelID, app_errors.ErrValidation)
		}
	}
	if err := pricing.ValidatePattern(request.Pattern); err != nil {
		return fmt.Errorf("invalid pattern: %v: %w", err, app_errors.ErrValidation)
	}
	if request.Priority < -10000 || request.Priority > 10000 {
		return fmt.Errorf("priority out of range: %w", app_errors.ErrValidation)
	}
	if request.Input.nanoUSD == nil &&
		request.Output.nanoUSD == nil &&
		request.CacheRead.nanoUSD == nil &&
		request.CacheWrite.nanoUSD == nil &&
		len(request.ContextTiers.tiers) == 0 &&
		len(request.ModeSchedules.schedules) == 0 {
		return fmt.Errorf("at least one price slot is required: %w", app_errors.ErrValidation)
	}
	for mode, schedule := range request.ModeSchedules.schedules {
		if !mode.Valid() || mode == pricing.ModeStandard {
			return fmt.Errorf("invalid mode schedule %q: %w", mode, app_errors.ErrValidation)
		}
		if !schedule.Prices.present {
			return fmt.Errorf("mode schedule %q prices are required: %w", mode, app_errors.ErrValidation)
		}
		if schedule.Prices.Input.nanoUSD == nil && schedule.Prices.Output.nanoUSD == nil &&
			schedule.Prices.CacheRead.nanoUSD == nil && schedule.Prices.CacheWrite.nanoUSD == nil {
			return fmt.Errorf("mode schedule %q has no base price: %w", mode, app_errors.ErrValidation)
		}
		if mode == pricing.ModeFast && len(schedule.ContextTiers.tiers) > 0 {
			return fmt.Errorf("fast mode does not support context tiers: %w", app_errors.ErrValidation)
		}
	}
	return nil
}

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

func (s *Service) ListModelPriceRules(
	ctx context.Context,
	search string,
) (ModelPriceRuleListResponse, error) {
	search = strings.TrimSpace(search)
	if utf8.RuneCountInString(search) > maxModelPriceSearchRunes {
		return ModelPriceRuleListResponse{}, app_errors.ErrValidation
	}
	if ctx == nil {
		ctx = context.Background()
	}
	s.writeMu.RLock()
	defer s.writeMu.RUnlock()
	var rows []models.ModelPriceRule
	if err := s.withReadSnapshot(ctx, func(tx *gorm.DB) error {
		return tx.Order("id ASC").Find(&rows).Error
	}); err != nil {
		return ModelPriceRuleListResponse{}, fmt.Errorf("load model price rules: %w", app_errors.ParseDBError(err))
	}

	items := make([]ModelPriceRuleDTO, 0, len(rows))
	for _, row := range rows {
		dto, err := projectModelPriceRuleDTO(row)
		if err != nil {
			return ModelPriceRuleListResponse{}, err
		}
		if !collectionMatchesKeywords(search, dto.Pattern, dto.ChannelID, dto.ChannelName) {
			continue
		}
		items = append(items, dto)
	}
	sort.SliceStable(items, func(i, j int) bool {
		leftScoped := items[i].ChannelID != ""
		rightScoped := items[j].ChannelID != ""
		if leftScoped != rightScoped {
			return leftScoped
		}
		if items[i].Priority != items[j].Priority {
			return items[i].Priority > items[j].Priority
		}
		leftSpec := pricing.PatternSpecificity(items[i].Pattern)
		rightSpec := pricing.PatternSpecificity(items[j].Pattern)
		if leftSpec != rightSpec {
			return leftSpec > rightSpec
		}
		if items[i].Pattern != items[j].Pattern {
			return items[i].Pattern < items[j].Pattern
		}
		return items[i].ID < items[j].ID
	})
	return ModelPriceRuleListResponse{Items: items}, nil
}

func (s *Service) CreateModelPriceRule(
	ctx context.Context,
	request ModelPriceRuleUpsertRequest,
) (ModelPriceRuleDTO, error) {
	if err := request.validate(); err != nil {
		return ModelPriceRuleDTO{}, err
	}
	contextTiers, err := buildContextPriceTiersJSON(request.ContextTiers.tiers)
	if err != nil {
		return ModelPriceRuleDTO{}, err
	}
	modeSchedules, err := buildModePriceSchedulesJSON(request.ModeSchedules.schedules)
	if err != nil {
		return ModelPriceRuleDTO{}, err
	}
	var result ModelPriceRuleDTO
	err = s.writePriceConfig(ctx, func(tx *gorm.DB, _ *catalog.Snapshot) (*pricing.Table, error) {
		if err := ensureUniqueModelPriceRule(tx, 0, request.ChannelID, request.Pattern); err != nil {
			return nil, err
		}
		nowMS, err := safeEpochMilliseconds(s.now())
		if err != nil {
			return nil, fmt.Errorf("timestamp model price rule create: %w", app_errors.ErrInternalServer)
		}
		row := models.ModelPriceRule{
			ChannelID:                              request.ChannelID,
			Pattern:                                request.Pattern,
			Priority:                               request.Priority,
			InputPriceNanoUSDPerMillionTokens:      cloneModelPriceValue(request.Input.nanoUSD),
			OutputPriceNanoUSDPerMillionTokens:     cloneModelPriceValue(request.Output.nanoUSD),
			CacheReadPriceNanoUSDPerMillionTokens:  cloneModelPriceValue(request.CacheRead.nanoUSD),
			CacheWritePriceNanoUSDPerMillionTokens: cloneModelPriceValue(request.CacheWrite.nanoUSD),
			ContextPriceTiers:                      contextTiers,
			ModePriceSchedules:                     modeSchedules,
			CreatedAtMS:                            nowMS,
			UpdatedAtMS:                            nowMS,
		}
		if err := tx.Create(&row).Error; err != nil {
			return nil, fmt.Errorf("create model price rule: %w", app_errors.ParseDBError(err))
		}
		table, err := loadPriceTable(ctx, tx)
		if err != nil {
			return nil, err
		}
		result, err = projectModelPriceRuleDTO(row)
		if err != nil {
			return nil, err
		}
		return table, nil
	})
	if err != nil {
		return ModelPriceRuleDTO{}, err
	}
	return result, nil
}

func (s *Service) UpdateModelPriceRule(
	ctx context.Context,
	id uint,
	request ModelPriceRuleUpsertRequest,
) (ModelPriceRuleDTO, error) {
	if id == 0 || uint64(id) > uint64(maxSafeInteger) {
		return ModelPriceRuleDTO{}, app_errors.ErrBadRequest
	}
	if err := request.validate(); err != nil {
		return ModelPriceRuleDTO{}, err
	}
	contextTiers, err := buildContextPriceTiersJSON(request.ContextTiers.tiers)
	if err != nil {
		return ModelPriceRuleDTO{}, err
	}
	modeSchedules, err := buildModePriceSchedulesJSON(request.ModeSchedules.schedules)
	if err != nil {
		return ModelPriceRuleDTO{}, err
	}
	var result ModelPriceRuleDTO
	err = s.writePriceConfig(ctx, func(tx *gorm.DB, _ *catalog.Snapshot) (*pricing.Table, error) {
		var row models.ModelPriceRule
		if err := tx.First(&row, id).Error; err != nil {
			return nil, fmt.Errorf("load model price rule: %w", app_errors.ParseDBError(err))
		}
		if err := ensureUniqueModelPriceRule(tx, id, request.ChannelID, request.Pattern); err != nil {
			return nil, err
		}
		nowMS, err := safeEpochMilliseconds(s.now())
		if err != nil {
			return nil, fmt.Errorf("timestamp model price rule update: %w", app_errors.ErrInternalServer)
		}
		row.ChannelID = request.ChannelID
		row.Pattern = request.Pattern
		row.Priority = request.Priority
		row.InputPriceNanoUSDPerMillionTokens = cloneModelPriceValue(request.Input.nanoUSD)
		row.OutputPriceNanoUSDPerMillionTokens = cloneModelPriceValue(request.Output.nanoUSD)
		row.CacheReadPriceNanoUSDPerMillionTokens = cloneModelPriceValue(request.CacheRead.nanoUSD)
		row.CacheWritePriceNanoUSDPerMillionTokens = cloneModelPriceValue(request.CacheWrite.nanoUSD)
		row.ContextPriceTiers = contextTiers
		row.ModePriceSchedules = modeSchedules
		row.UpdatedAtMS = nowMS
		if err := tx.Model(&models.ModelPriceRule{}).
			Where("id = ?", id).
			Updates(map[string]any{
				"channel_id": row.ChannelID,
				"pattern":    row.Pattern,
				"priority":   row.Priority,
				"input_price_nano_usd_per_million_tokens":       row.InputPriceNanoUSDPerMillionTokens,
				"output_price_nano_usd_per_million_tokens":      row.OutputPriceNanoUSDPerMillionTokens,
				"cache_read_price_nano_usd_per_million_tokens":  row.CacheReadPriceNanoUSDPerMillionTokens,
				"cache_write_price_nano_usd_per_million_tokens": row.CacheWritePriceNanoUSDPerMillionTokens,
				"context_price_tiers":                           row.ContextPriceTiers,
				"mode_price_schedules":                          row.ModePriceSchedules,
				"updated_at_ms":                                 row.UpdatedAtMS,
			}).Error; err != nil {
			return nil, fmt.Errorf("update model price rule: %w", app_errors.ParseDBError(err))
		}
		table, err := loadPriceTable(ctx, tx)
		if err != nil {
			return nil, err
		}
		result, err = projectModelPriceRuleDTO(row)
		if err != nil {
			return nil, err
		}
		return table, nil
	})
	if err != nil {
		return ModelPriceRuleDTO{}, err
	}
	return result, nil
}

func (s *Service) DeleteModelPriceRule(ctx context.Context, id uint) error {
	if id == 0 || uint64(id) > uint64(maxSafeInteger) {
		return app_errors.ErrBadRequest
	}
	return s.writePriceConfig(ctx, func(tx *gorm.DB, _ *catalog.Snapshot) (*pricing.Table, error) {
		result := tx.Where("id = ?", id).Delete(&models.ModelPriceRule{})
		if result.Error != nil {
			return nil, fmt.Errorf("delete model price rule: %w", app_errors.ParseDBError(result.Error))
		}
		if result.RowsAffected == 0 {
			return nil, app_errors.ErrResourceNotFound
		}
		return loadPriceTable(ctx, tx)
	})
}

func (s *Service) PreviewModelPriceMatch(
	_ context.Context,
	request ModelPriceMatchPreviewRequest,
) (ModelPriceMatchPreviewResponse, error) {
	modelID := strings.TrimSpace(request.ModelID)
	if modelID == "" {
		return ModelPriceMatchPreviewResponse{}, app_errors.ErrValidation
	}
	if request.ChannelID != "" {
		if _, ok := channel.BuiltInMetadata(channel.ID(request.ChannelID)); !ok {
			return ModelPriceMatchPreviewResponse{}, app_errors.ErrValidation
		}
	}
	empty := ModelPriceMatchPreviewResponse{
		MatchKind:     "none",
		ContextTiers:  []ModelPriceContextTierDTO{},
		ModeSchedules: map[pricing.Mode]ModelPriceScheduleDTO{},
	}
	table := s.priceRuntime.Load()
	if table == nil {
		return empty, nil
	}
	identity := pricing.Identity{ChannelID: request.ChannelID, ModelID: modelID}
	rule, matchedPattern, ok := table.LookupWithMatch(identity)
	if !ok {
		return empty, nil
	}
	if matchedPattern == "" &&
		!rule.Prices.Input.Set &&
		!rule.Prices.Output.Set &&
		!rule.Prices.CacheRead.Set &&
		!rule.Prices.CacheWrite.Set &&
		len(rule.ContextTiers) == 0 &&
		len(rule.ModeSchedules) == 0 {
		return empty, nil
	}
	prices := projectPriceSlots(rule.Prices)
	resp := ModelPriceMatchPreviewResponse{
		MatchKind:     "exact",
		Prices:        &prices,
		ContextTiers:  projectContextPriceTiers(rule.ContextTiers),
		ModeSchedules: projectModeSchedules(rule.ModeSchedules),
	}
	if matchedPattern != "" {
		resp.MatchKind = "pattern"
		patternCopy := matchedPattern
		resp.MatchedPattern = &patternCopy
		if matchedRule, found := table.MatchPatternRule(identity); found && matchedRule.ID > 0 {
			idCopy := matchedRule.ID
			resp.MatchedRuleID = &idCopy
		}
	}
	return resp, nil
}

func ensureUniqueModelPriceRule(tx *gorm.DB, excludeID uint, channelID, pattern string) error {
	var existing []models.ModelPriceRule
	query := tx.Where("channel_id = ?", channelID)
	if excludeID > 0 {
		query = query.Where("id <> ?", excludeID)
	}
	if err := query.Select("id", "pattern").Find(&existing).Error; err != nil {
		return fmt.Errorf("check duplicate model price rule: %w", app_errors.ParseDBError(err))
	}
	lowerPattern := strings.ToLower(pattern)
	for _, row := range existing {
		if strings.ToLower(row.Pattern) == lowerPattern {
			return &app_errors.APIError{
				HTTPStatus: http.StatusConflict,
				Code:       "MODEL_PRICE_RULE_DUPLICATE",
				Message:    "A price rule with the same channel and pattern already exists",
			}
		}
	}
	return nil
}

func projectModelPriceRuleDTO(row models.ModelPriceRule) (ModelPriceRuleDTO, error) {
	pattern, err := persistedPricePatternRule(row)
	if err != nil {
		return ModelPriceRuleDTO{}, fmt.Errorf("decode model price rule: %w", app_errors.ErrInternalServer)
	}
	channelName := ""
	if row.ChannelID != "" {
		if descriptor, ok := channel.BuiltInMetadata(channel.ID(row.ChannelID)); ok {
			channelName = descriptor.Name
		} else {
			channelName = row.ChannelID
		}
	}
	return ModelPriceRuleDTO{
		ID:            row.ID,
		ChannelID:     row.ChannelID,
		ChannelName:   channelName,
		Pattern:       row.Pattern,
		Priority:      row.Priority,
		Prices:        projectPriceSlots(pattern.Prices),
		ContextTiers:  projectContextPriceTiers(pattern.ContextTiers),
		ModeSchedules: projectModeSchedules(pattern.ModeSchedules),
		UpdatedAtMS:   row.UpdatedAtMS,
	}, nil
}

func modelPriceRuleMutationLocator(c *gin.Context) string {
	id, err := parseModelPriceRowID(c.Param("id"))
	if err != nil {
		return "model-price-rule:unknown"
	}
	return fmt.Sprintf("model-price-rule:%d", id)
}

func (s *Server) handleSearchModelPriceCatalog(c *gin.Context) {
	values, apiErr := parseCollectionQueryValues(
		c.Request.URL.RawQuery,
		c.Request.URL.ForceQuery,
		"q",
		"limit",
	)
	if apiErr != nil {
		writeServiceError(c, "search_model_price_catalog", apiErr)
		return
	}
	search, ok := collectionQueryText(values, "q", maxModelPriceSearchRunes)
	if !ok {
		writeServiceError(c, "search_model_price_catalog", app_errors.ErrValidation)
		return
	}
	limit := defaultCatalogSearchLimit
	if rawLimit, present := singleQueryValue(values, "limit"); present {
		parsed, err := strconv.Atoi(rawLimit)
		if err != nil || parsed <= 0 || parsed > maxCatalogSearchLimit {
			writeServiceError(c, "search_model_price_catalog", app_errors.ErrValidation)
			return
		}
		limit = parsed
	}
	result, err := s.service.SearchModelPriceCatalog(c.Request.Context(), search, limit)
	if err != nil {
		writeServiceError(c, "search_model_price_catalog", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleListModelPriceRules(c *gin.Context) {
	values, apiErr := parseCollectionQueryValues(
		c.Request.URL.RawQuery,
		c.Request.URL.ForceQuery,
		"search",
	)
	if apiErr != nil {
		writeServiceError(c, "list_model_price_rules", apiErr)
		return
	}
	search, ok := collectionQueryText(values, "search", maxModelPriceSearchRunes)
	if !ok {
		writeServiceError(c, "list_model_price_rules", app_errors.ErrValidation)
		return
	}
	result, err := s.service.ListModelPriceRules(c.Request.Context(), search)
	if err != nil {
		writeServiceError(c, "list_model_price_rules", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleCreateModelPriceRule(c *gin.Context) {
	if !requireEmptyQuery(c, "create_model_price_rule") {
		return
	}
	var request ModelPriceRuleUpsertRequest
	if err := bindStrictJSON(c, &request); err != nil {
		writeServiceError(c, "create_model_price_rule", mapControlJSONError(err))
		return
	}
	result, err := s.service.CreateModelPriceRule(c.Request.Context(), request)
	if err != nil {
		writeServiceError(c, "create_model_price_rule", err)
		return
	}
	setMutationResourceLocator(c, fmt.Sprintf("model-price-rule:%d", result.ID))
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleUpdateModelPriceRule(c *gin.Context) {
	id, err := parseModelPriceRowID(c.Param("id"))
	if err != nil {
		writeServiceError(c, "update_model_price_rule", app_errors.ErrBadRequest)
		return
	}
	setMutationResourceLocator(c, fmt.Sprintf("model-price-rule:%d", id))
	if !requireEmptyQuery(c, "update_model_price_rule") {
		return
	}
	var request ModelPriceRuleUpsertRequest
	if err := bindStrictJSON(c, &request); err != nil {
		writeServiceError(c, "update_model_price_rule", mapControlJSONError(err))
		return
	}
	result, err := s.service.UpdateModelPriceRule(c.Request.Context(), id, request)
	if err != nil {
		writeServiceError(c, "update_model_price_rule", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleDeleteModelPriceRule(c *gin.Context) {
	id, err := parseModelPriceRowID(c.Param("id"))
	if err != nil {
		writeServiceError(c, "delete_model_price_rule", app_errors.ErrBadRequest)
		return
	}
	setMutationResourceLocator(c, fmt.Sprintf("model-price-rule:%d", id))
	if !requireEmptyQuery(c, "delete_model_price_rule") {
		return
	}
	if err := s.service.DeleteModelPriceRule(c.Request.Context(), id); err != nil {
		writeServiceError(c, "delete_model_price_rule", err)
		return
	}
	response.SuccessI18n(c, "common.success", nil)
}

func (s *Server) handlePreviewModelPriceMatch(c *gin.Context) {
	if !requireEmptyQuery(c, "preview_model_price_match") {
		return
	}
	var request ModelPriceMatchPreviewRequest
	if err := bindStrictJSON(c, &request); err != nil {
		writeServiceError(c, "preview_model_price_match", mapControlJSONError(err))
		return
	}
	result, err := s.service.PreviewModelPriceMatch(c.Request.Context(), request)
	if err != nil {
		writeServiceError(c, "preview_model_price_match", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}
