package control

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"gorm.io/gorm"

	"gpt-load/internal/channel"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/pricing"
	"gpt-load/internal/state"
	stateloader "gpt-load/internal/state/loader"
	"gpt-load/internal/storage/models"
)

type GroupModelsUpdateRequest struct {
	Models   optionalGroupModels `json:"models"`
	schedule bool
}

type GroupModelResponse struct {
	ReasoningEffort *string `json:"reasoning_effort,omitempty"`
	Enabled         *bool   `json:"enabled,omitempty"`

	ID             string                     `json:"id"`
	Alias          string                     `json:"alias"`
	TestAlias      string                     `json:"test_alias"`
	AliasEnabled   bool                       `json:"alias_enabled"`
	ClientModel    string                     `json:"client_model"`
	EntryID        string                     `json:"entry_id"`
	Weight         *int                       `json:"weight"`
	Priority       *int                       `json:"priority"`
	CircuitBreaker *state.EntryCircuitBreaker `json:"circuit_breaker"`
	// ConcurrencyLimit reflects the stored cap; always present, 0 = unlimited.
	ConcurrencyLimit int           `json:"concurrency_limit"`
	PricingStatus    PricingStatus `json:"pricing_status"`
	PriceID          *uint         `json:"price_id,omitempty"`
}

type GroupModelsResponse struct {
	Items   []GroupModelResponse `json:"items"`
	Total   int                  `json:"total"`
	Pending int                  `json:"pending"`
}

type ModelNameConflict struct {
	ClientModel string `json:"client_model"`
	Indexes     []int  `json:"indexes"`
}

type ModelNameConflictData struct {
	Conflicts []ModelNameConflict `json:"conflicts"`
}

// groupModelEntry decodes a persisted group model entry. It extends the
// legacy {id, alias} rows with the optional route-entry weight/priority
// fields (design §3) and, unlike GroupModel, tolerates unknown storage keys
// so older readers never fail on rows written with new fields.
type groupModelEntry struct {
	ID              string                     `json:"id"`
	Alias           string                     `json:"alias"`
	TestAlias       string                     `json:"test_alias,omitempty"`
	EntryID         string                     `json:"entry_id,omitempty"`
	ReasoningEffort string                     `json:"reasoning_effort,omitempty"`
	Weight          *int                       `json:"weight,omitempty"`
	Priority        *int                       `json:"priority,omitempty"`
	Enabled         *bool                      `json:"enabled,omitempty"`
	CircuitBreaker  *state.EntryCircuitBreaker `json:"circuit_breaker,omitempty"`
	// ConcurrencyLimit caps concurrent in-flight requests of this entry;
	// 0 means unlimited.
	ConcurrencyLimit int `json:"concurrency_limit,omitempty"`
}

func assignMissingTestAliases(db *gorm.DB, groupModels []GroupModel) error {
	used, err := collectUsedModelNames(db)
	if err != nil {
		return err
	}
	for index := range groupModels {
		if groupModels[index].TestAlias != "" {
			if err := state.ValidateTestAlias(groupModels[index].TestAlias); err != nil {
				return err
			}
			used[groupModels[index].TestAlias] = struct{}{}
			continue
		}
		alias, err := state.GenerateTestAlias(used)
		if err != nil {
			return err
		}
		groupModels[index].TestAlias = alias
		used[alias] = struct{}{}
	}
	return nil
}

func collectUsedModelNames(db *gorm.DB) (map[string]struct{}, error) {
	var rows []models.Group
	if err := db.Select("models").Order("id ASC").Find(&rows).Error; err != nil {
		return nil, err
	}
	used := make(map[string]struct{})
	for _, row := range rows {
		var groupModels []groupModelEntry
		if err := decodeGroupDiscoveryJSON(row.Models, &groupModels); err != nil {
			return nil, err
		}
		for _, model := range groupModels {
			upstream := strings.TrimSpace(model.ID)
			if upstream != "" {
				used[upstream] = struct{}{}
			}
			if external := state.ExternalModelName(upstream, model.Alias); external != "" {
				used[external] = struct{}{}
			}
			if model.TestAlias != "" {
				used[model.TestAlias] = struct{}{}
			}
		}
	}
	return used, nil
}

func cloneEntryCircuitBreaker(value *state.EntryCircuitBreaker) *state.EntryCircuitBreaker {
	if value == nil {
		return nil
	}
	result := &state.EntryCircuitBreaker{}
	if value.BlacklistThreshold != nil {
		v := *value.BlacklistThreshold
		result.BlacklistThreshold = &v
	}
	if value.CooldownSeconds != nil {
		v := *value.CooldownSeconds
		result.CooldownSeconds = &v
	}
	return result
}
func (model groupModelEntry) toModelConfig() state.ModelConfig {
	return state.ModelConfig{
		ID: model.ID, Alias: model.Alias, TestAlias: model.TestAlias, EntryID: model.EntryID,
		ReasoningEffort: model.ReasoningEffort,
		Weight:          cloneInt(model.Weight), Priority: cloneInt(model.Priority),
		Enabled:          model.Enabled,
		CircuitBreaker:   cloneEntryCircuitBreaker(model.CircuitBreaker),
		ConcurrencyLimit: model.ConcurrencyLimit,
	}
}

// GetGroupModels lazily backfills persisted route-entry identities and republishes
// the runtime catalog whenever the persisted models disagree with what was last
// published. Routing the write through writeGroupConfig keeps the barrier,
// transaction, publication and post-commit recovery identical to every other
// config write; detecting runtime staleness (not just a dirty database write)
// guarantees a retry republishes after a failed publication instead of
// short-circuiting on changed==false.
func (s *Service) GetGroupModels(ctx context.Context, groupID uint) (GroupModelsResponse, error) {
	return s.getGroupModels(ctx, groupID, false)
}

func (s *Service) getGroupModels(ctx context.Context, groupID uint, schedule bool) (GroupModelsResponse, error) {
	if groupID == 0 {
		return GroupModelsResponse{}, app_errors.ErrBadRequest
	}

	group, err := loadGroupRow(s.db.WithContext(ctx), groupID)
	if err != nil {
		return GroupModelsResponse{}, err
	}
	groupModels := make([]groupModelEntry, 0)
	if err := decodeGroupDiscoveryJSON(group.Models, &groupModels); err != nil {
		return GroupModelsResponse{}, fmt.Errorf("decode group %d models: %w", group.ID, err)
	}

	if s.groupModelsRuntimeStale(groupID, groupModels) {
		committed, committedGroup, err := s.backfillGroupModelEntryIDs(ctx, groupID)
		if err != nil {
			return GroupModelsResponse{}, withControlOperationContext(err, groupID, 0)
		}
		group = committedGroup
		groupModels = committed
	}
	rows, err := loadModelPriceRows(ctx, s.db)
	if err != nil {
		return GroupModelsResponse{}, app_errors.ParseDBError(err)
	}

	return mapGroupModelsResponse(group.ChannelID, groupModels, rows, schedule)
}

func (s *Service) backfillGroupModelEntryIDs(
	ctx context.Context,
	groupID uint,
) ([]groupModelEntry, models.Group, error) {
	var committed []groupModelEntry
	var committedGroup models.Group
	_, err := s.writeGroupConfig(ctx, func(tx *gorm.DB) error {
		row, loadErr := loadGroupRow(tx, groupID)
		if loadErr != nil {
			return loadErr
		}
		stored, decodeErr := decodeStoredGroupModels(row.Models, groupID)
		if decodeErr != nil {
			return decodeErr
		}
		if !hasGroupModelTestAlias(stored) {
			if err := stateloader.BackfillTestAliasesInTransaction(tx); err != nil {
				return err
			}
			row, loadErr = loadGroupRow(tx, groupID)
			if loadErr != nil {
				return loadErr
			}
			stored, decodeErr = decodeStoredGroupModels(row.Models, groupID)
			if decodeErr != nil {
				return decodeErr
			}
		}
		if err := assignMissingGroupModelEntryIDs(tx, groupID, stored); err != nil {
			return err
		}
		committed = stored
		committedGroup = row
		return nil
	}, nil)
	return committed, committedGroup, err
}

func decodeStoredGroupModels(raw models.JSON, groupID uint) ([]groupModelEntry, error) {
	stored := make([]groupModelEntry, 0)
	if err := decodeGroupDiscoveryJSON(raw, &stored); err != nil {
		return nil, fmt.Errorf("decode group %d models: %w", groupID, err)
	}
	return stored, nil
}

func hasGroupModelTestAlias(models []groupModelEntry) bool {
	for _, model := range models {
		if model.TestAlias == "" {
			return false
		}
	}
	return true
}

func assignMissingGroupModelEntryIDs(tx *gorm.DB, groupID uint, stored []groupModelEntry) error {
	used := make(map[string]struct{}, len(stored))
	for _, model := range stored {
		if model.EntryID != "" {
			used[model.EntryID] = struct{}{}
		}
	}
	changed := false
	for index := range stored {
		if stored[index].EntryID != "" {
			continue
		}
		entryID, err := newEntryID(used)
		if err != nil {
			return app_errors.ErrInternalServer
		}
		stored[index].EntryID = entryID
		changed = true
	}
	if !changed {
		return nil
	}
	encoded, err := json.Marshal(stored)
	if err != nil {
		return app_errors.ErrInternalServer
	}
	if err := tx.Model(&models.Group{}).
		Where("id = ?", groupID).
		Update("models", models.JSON(encoded)).Error; err != nil {
		return app_errors.ParseDBError(err)
	}
	return nil
}

// groupModelsRuntimeStale reports whether the published runtime catalog
// disagrees with persisted route-entry identities or schedule fields. Missing
// identities require a write; mismatches require republication (for example,
// when publication failed after the database commit).
func (s *Service) groupModelsRuntimeStale(groupID uint, groupModels []groupModelEntry) bool {
	if s.manager == nil {
		return false
	}
	snapshot := s.manager.Current()
	if snapshot == nil {
		return true
	}
	catalog, exists := snapshot.GroupCatalog[groupID]
	if !exists || len(catalog.Models) != len(groupModels) {
		return true
	}
	for index, model := range groupModels {
		runtimeModel := catalog.Models[index]
		if model.TestAlias == "" || model.EntryID == "" {
			return true
		}
		if runtimeModel.ID != model.ID || runtimeModel.Alias != model.Alias ||
			runtimeModel.TestAlias != model.TestAlias || runtimeModel.EntryID != model.EntryID ||
			runtimeModel.ReasoningEffort != model.ReasoningEffort ||
			(runtimeModel.Enabled == nil || *runtimeModel.Enabled) != (model.Enabled == nil || *model.Enabled) {
			return true
		}
	}
	return false
}

func mapGroupModelsResponse(
	channelID string,
	groupModels []groupModelEntry,
	rows modelPriceRows,
	includeSchedule ...bool,
) (GroupModelsResponse, error) {
	result := GroupModelsResponse{Items: make([]GroupModelResponse, 0, len(groupModels))}
	for _, model := range groupModels {
		item := GroupModelResponse{
			ID:               model.ID,
			Alias:            model.Alias,
			TestAlias:        model.TestAlias,
			AliasEnabled:     model.Alias != "",
			ClientModel:      model.ID,
			EntryID:          model.EntryID,
			Weight:           cloneInt(model.Weight),
			Priority:         cloneInt(model.Priority),
			CircuitBreaker:   cloneEntryCircuitBreaker(model.CircuitBreaker),
			ConcurrencyLimit: model.ConcurrencyLimit,
			PricingStatus:    PricingStatusPending,
		}
		if len(includeSchedule) > 0 && includeSchedule[0] {
			effort := model.ReasoningEffort
			enabled := model.Enabled == nil || *model.Enabled
			item.ReasoningEffort = &effort
			item.Enabled = &enabled
		}
		if item.AliasEnabled {
			item.ClientModel = model.Alias
		}
		if price, priceExists := rows[pricing.Identity{ChannelID: channelID, ModelID: model.ID}]; priceExists {
			item.PricingStatus = resolvePricingStatus(price)
			item.PriceID = &price.ID
		}
		if item.PricingStatus == PricingStatusPending {
			result.Pending++
		}
		result.Items = append(result.Items, item)
	}
	result.Total = len(result.Items)
	return result, nil
}

func (s *Service) UpdateGroupModels(
	ctx context.Context,
	groupID uint,
	request GroupModelsUpdateRequest,
) (GroupModelsResponse, error) {
	if groupID == 0 {
		return GroupModelsResponse{}, app_errors.ErrBadRequest
	}
	if !request.Models.Set {
		return GroupModelsResponse{}, app_errors.ErrValidation
	}
	normalized, err := normalizeGroupModels(request.Models.Values)
	if err != nil {
		return GroupModelsResponse{}, err
	}
	modelIDsChanged := false
	_, err = s.writeGroupConfig(ctx, func(tx *gorm.DB) error {
		group, err := loadGroupRow(tx, groupID)
		if err != nil {
			return err
		}
		if err := validateGroupRowCandidate(ctx, tx, group, s.channelRegistry); err != nil {
			return fmt.Errorf("validate existing group %d: %w", groupID, app_errors.ErrInternalServer)
		}
		var previous []groupModelEntry
		if err := decodeGroupDiscoveryJSON(group.Models, &previous); err != nil {
			return fmt.Errorf("decode group %d models: %w", groupID, app_errors.ErrInternalServer)
		}
		modelIDsChanged = !sameGroupModelIDs(previous, normalized)
		preserved, preserveErr := preserveGroupModelFields(previous, normalized)
		if preserveErr != nil {
			return preserveErr
		}
		if request.schedule {
			providerKind, ok := s.channelRegistry.ProviderKind(channel.ID(group.ChannelID))
			if !ok {
				return app_errors.ErrValidation
			}
			for i := range preserved {
				model := &preserved[i]
				if model.reasoningSet && !model.reasoningNull {
					value, err := canonicalScheduleReasoningEffort(model.ReasoningEffort)
					if err != nil {
						return err
					}
					model.ReasoningEffort = value
				}
				if (providerKind == channel.ProviderGemini || providerKind == channel.ProviderGoogleVertex) && model.ReasoningEffort == "none" {
					return app_errors.ErrValidation
				}
			}
		}
		if err := assignMissingTestAliases(tx, preserved); err != nil {
			return fmt.Errorf("assign group %d model test aliases: %w", groupID, err)
		}
		encoded, err := json.Marshal(preserved)
		if err != nil {
			return fmt.Errorf("encode group models: %w", err)
		}

		group.Models = models.JSON(encoded)
		if err := validateGroupRowCandidate(ctx, tx, group, s.channelRegistry); err != nil {
			return app_errors.ErrValidation
		}
		if err := tx.Model(&models.Group{}).
			Where("id = ?", groupID).
			Update("models", group.Models).Error; err != nil {
			return app_errors.ParseDBError(err)
		}
		return nil
	}, nil)
	if err != nil {
		return GroupModelsResponse{}, withControlOperationContext(err, groupID, 0)
	}
	if modelIDsChanged && s.catalogSync != nil {
		s.catalogSync.RequestGroupSync()
	}
	result, err := s.getGroupModels(ctx, groupID, request.schedule)
	if err != nil {
		return GroupModelsResponse{}, fmt.Errorf(
			"load group %d models after update: %w",
			groupID,
			app_errors.ErrInternalServer,
		)
	}
	return result, nil
}

func preserveGroupModelFields(previous []groupModelEntry, requested []GroupModel) ([]GroupModel, error) {
	previousByEntryID := make(map[string]groupModelEntry, len(previous))
	previousByModel := make(map[string][]groupModelEntry, len(previous))
	usedEntryIDs := make(map[string]struct{}, len(previous))
	for _, model := range previous {
		if model.EntryID != "" {
			previousByEntryID[model.EntryID] = model
			usedEntryIDs[model.EntryID] = struct{}{}
		}
		key := model.ID + "\x00" + model.Alias
		previousByModel[key] = append(previousByModel[key], model)
	}
	// 同一组中 ID 相同的多条新行无法共享同一个已保存条目。
	// 每个已保存条目仅归首次匹配到它的新行所有；
	// 后续新行再次命中同一个已保存条目时视为不存在，以便分配新的 EntryID。
	assigned := make(map[string]struct{}, len(previous))
	result := make([]GroupModel, 0, len(requested))
	for _, model := range requested {
		var preserved groupModelEntry
		exists := false
		if model.EntryID != "" {
			preserved, exists = previousByEntryID[model.EntryID]
		}
		if !exists {
			// 精确匹配（含别名）优先，无精确匹配时回退到同 ID 的无别名条目。
			matches := previousByModel[model.ID+"\x00"+model.Alias]
			if len(matches) == 0 {
				matches = previousByModel[model.ID+"\x00"]
			}
			if len(matches) == 1 {
				if _, alreadyAssigned := assigned[matches[0].EntryID]; !alreadyAssigned {
					preserved, exists = matches[0], true
				}
			}
		}
		if exists {
			assigned[preserved.EntryID] = struct{}{}
		}
		if model.EntryID == "" && exists {
			model.EntryID = preserved.EntryID
		}
		if model.EntryID == "" {
			entryID, err := newEntryID(usedEntryIDs)
			if err != nil {
				return nil, app_errors.ErrInternalServer
			}
			model.EntryID = entryID
		}
		if !model.weightSet && exists {
			model.Weight = cloneInt(preserved.Weight)
		}
		if !model.prioritySet && exists {
			model.Priority = cloneInt(preserved.Priority)
		}
		if exists && !model.enabledSet {
			model.Enabled = preserved.Enabled
		}
		if !model.circuitBreakerSet && exists {
			model.CircuitBreaker = cloneEntryCircuitBreaker(preserved.CircuitBreaker)
		}
		// concurrency_limit 缺失保持已存值；显式 0 重新放开为该条目的“不限”。
		if !model.concurrencyLimitSet && exists {
			model.ConcurrencyLimit = preserved.ConcurrencyLimit
		}
		if exists && !model.reasoningSet {
			model.ReasoningEffort = preserved.ReasoningEffort
		}
		if exists {
			model.TestAlias = preserved.TestAlias
		}
		result = append(result, model)
	}
	return result, nil
}

func sameGroupModelIDs(left []groupModelEntry, right []GroupModel) bool {
	if len(left) != len(right) {
		return false
	}
	ids := make(map[string]struct{}, len(left))
	for _, model := range left {
		ids[model.ID] = struct{}{}
	}
	if len(ids) != len(right) {
		return false
	}
	for _, model := range right {
		if _, exists := ids[model.ID]; !exists {
			return false
		}
	}
	return true
}
