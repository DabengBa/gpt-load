package control

import (
	"sort"
	"strings"

	app_errors "gpt-load/internal/platform/errors"
)

func normalizeGroupModels(values []GroupModel) ([]GroupModel, error) {
	result := make([]GroupModel, 0, len(values))
	// 同一对外名下的多条目是合法的路由映射（设计 §3）；仅当同一对外名重复
	// 同一上游模型时才构成冲突。
	indexesByClientModel := make(map[string]map[string][]int, len(values))
	clientModelOrder := make([]string, 0, len(values))
	for index, value := range values {
		if value.ReasoningEffort != "" && !value.reasoningSet {
			return nil, app_errors.ErrValidation
		}
		normalized := GroupModel{
			ID:                strings.TrimSpace(value.ID),
			EntryID:           strings.TrimSpace(value.EntryID),
			Weight:            cloneInt(value.Weight),
			Priority:          cloneInt(value.Priority),
			CircuitBreaker:    cloneEntryCircuitBreaker(value.CircuitBreaker),
			weightSet:         value.weightSet || value.Weight != nil,
			prioritySet:       value.prioritySet || value.Priority != nil,
			circuitBreakerSet: value.circuitBreakerSet || value.CircuitBreaker != nil,

			ConcurrencyLimit:    value.ConcurrencyLimit,
			concurrencyLimitSet: value.concurrencyLimitSet || value.ConcurrencyLimit != 0,
			ReasoningEffort:     value.ReasoningEffort,
			reasoningSet:        value.reasoningSet,
			reasoningNull:       value.reasoningNull,
			enabledSet:          value.enabledSet,
		}
		if value.enabledSet {
			normalized.Enabled = value.Enabled
		}
		if err := validateConcurrencyLimit(normalized.ConcurrencyLimit); err != nil {
			return nil, app_errors.ErrValidation
		}

		if normalized.ID == "" {
			return nil, app_errors.ErrValidation
		}
		alias := strings.TrimSpace(value.Alias)
		aliasEnabled := value.AliasEnabled
		if aliasEnabled {
			if alias == "" {
				return nil, app_errors.ErrValidation
			}
			normalized.Alias = alias
		}
		clientModel := normalized.ID
		if normalized.Alias != "" {
			clientModel = normalized.Alias
		}
		if _, exists := indexesByClientModel[clientModel]; !exists {
			clientModelOrder = append(clientModelOrder, clientModel)
			indexesByClientModel[clientModel] = make(map[string][]int)
		}
		indexesByClientModel[clientModel][normalized.ID] = append(
			indexesByClientModel[clientModel][normalized.ID], index)
		result = append(result, normalized)
	}
	conflicts := make([]ModelNameConflict, 0)
	for _, clientModel := range clientModelOrder {
		ids := indexesByClientModel[clientModel]
		conflictIndexes := make([]int, 0, 2)
		for _, id := range sortedModelEntryIDs(ids) {
			if len(ids[id]) < 2 {
				continue
			}
			conflictIndexes = append(conflictIndexes, ids[id]...)
		}
		sort.Ints(conflictIndexes)
		if len(conflictIndexes) < 2 {
			continue
		}
		conflicts = append(conflicts, ModelNameConflict{
			ClientModel: clientModel,
			Indexes:     conflictIndexes,
		})
	}
	if len(conflicts) > 0 {
		return nil, app_errors.NewAPIErrorWithData(
			app_errors.ErrModelNameConflict,
			ModelNameConflictData{Conflicts: conflicts},
		)
	}
	return result, nil
}
