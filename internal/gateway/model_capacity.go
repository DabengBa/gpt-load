package gateway

import (
	"iter"

	"gpt-load/internal/catalog"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

// Both catalog selection and aggregation must see the same eligible routes.
func capacityTargets(snapshot *state.ConfigSnapshot, accessKey state.AccessKeyView, id string) iter.Seq[catalog.ModelIdentity] {
	return func(yield func(catalog.ModelIdentity) bool) {
		for _, selectedProtocol := range modelListProtocols(protocol.OpenAICompletions) {
			if len(accessKey.Filters.Protocols) > 0 {
				if _, ok := accessKey.Filters.Protocols[selectedProtocol]; !ok {
					continue
				}
			}
			for _, byModel := range snapshot.ExecutionCandidates[selectedProtocol] {
				for _, target := range byModel[id] {
					if !target.Enabled {
						continue
					}
					if len(accessKey.Filters.Groups) > 0 {
						if _, ok := accessKey.Filters.Groups[target.GroupID]; !ok {
							continue
						}
					}
					if !yield(catalog.ModelIdentity{ProviderID: target.ResolvedTarget.CatalogProviderID, ModelID: target.UpstreamModelID}) {
						return
					}
				}
			}
		}
	}
}

// visibleModelCapacities 只展示所有可选目标都明确声明的安全下界，不推断渠道或模型身份。
func visibleModelCapacities(snapshot *state.ConfigSnapshot, accessKey state.AccessKeyView, id string, generation *catalog.Snapshot) catalog.ModelLimits {
	if snapshot == nil || generation == nil {
		return catalog.ModelLimits{}
	}
	var result catalog.ModelLimits
	seen := false
	for target := range capacityTargets(snapshot, accessKey, id) {
		var limits catalog.ModelLimits
		if target.ProviderID != "" && target.ModelID != "" {
			limits = generation.Providers[target.ProviderID].Models[target.ModelID].Metadata.Limits
		}
		if !seen {
			result = catalog.ModelLimits{
				Context: positiveModelCapacity(limits.Context),
				Input:   positiveModelCapacity(limits.Input),
				Output:  positiveModelCapacity(limits.Output),
			}
			seen = true
			continue
		}
		result.Context = minimumModelCapacity(result.Context, limits.Context)
		result.Input = minimumModelCapacity(result.Input, limits.Input)
		result.Output = minimumModelCapacity(result.Output, limits.Output)
	}
	return result
}

func capacityIdentities(snapshot *state.ConfigSnapshot, accessKey state.AccessKeyView, ids []string) []catalog.ModelIdentity {
	var result []catalog.ModelIdentity
	for _, id := range ids {
		for target := range capacityTargets(snapshot, accessKey, id) {
			result = append(result, target)
		}
	}
	return result
}

func positiveModelCapacity(value *int64) *int64 {
	if value == nil || *value <= 0 {
		return nil
	}
	return value
}

func minimumModelCapacity(current, next *int64) *int64 {
	if current == nil || positiveModelCapacity(next) == nil {
		return nil
	}
	if *next < *current {
		return next
	}
	return current
}
