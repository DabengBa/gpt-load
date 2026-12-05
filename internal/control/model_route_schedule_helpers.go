package control

import (
	"sort"
	"time"

	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

type scheduleCandidateKey struct {
	groupID uint
	entryID string
}

type scheduleIndexContext struct {
	protocol  protocol.Protocol
	operation execution.Operation
}

type scheduleIndexAccumulator struct {
	candidates map[scheduleCandidateKey]struct{}
	groups     map[uint]struct{}
	cooled     int
	blacklist  int
}

func collectModelRouteScheduleIndexItems(
	observation runtimeObservation,
	runtimeByKey map[state.RouteEntryKey]state.EntryRuntimeView,
	testAliases map[string]struct{},
) map[string]map[scheduleIndexContext]*scheduleIndexAccumulator {
	items := make(map[string]map[scheduleIndexContext]*scheduleIndexAccumulator)
	for protocolKey, byOperation := range observation.snapshot.ExecutionRouteCatalog {
		for operationKey, byModel := range byOperation {
			for external, targets := range byModel {
				if _, hidden := testAliases[external]; hidden ||
					external == state.NoModelRouteKey || len(targets) == 0 {
					continue
				}
				context := scheduleIndexContext{protocol: protocolKey, operation: operationKey}
				accumulator := ensureScheduleIndexAccumulator(items, external, context)
				for _, target := range targets {
					addScheduleIndexCandidate(accumulator, target, runtimeByKey, observation.observedAt)
				}
			}
		}
	}
	return items
}

func ensureScheduleIndexAccumulator(
	items map[string]map[scheduleIndexContext]*scheduleIndexAccumulator,
	external string,
	context scheduleIndexContext,
) *scheduleIndexAccumulator {
	contexts, exists := items[external]
	if !exists {
		contexts = make(map[scheduleIndexContext]*scheduleIndexAccumulator)
		items[external] = contexts
	}
	accumulator, exists := contexts[context]
	if !exists {
		accumulator = &scheduleIndexAccumulator{
			candidates: make(map[scheduleCandidateKey]struct{}),
			groups:     make(map[uint]struct{}),
		}
		contexts[context] = accumulator
	}
	return accumulator
}

func addScheduleIndexCandidate(
	accumulator *scheduleIndexAccumulator,
	target state.RouteTarget,
	runtimeByKey map[state.RouteEntryKey]state.EntryRuntimeView,
	observedAt time.Time,
) {
	key := scheduleCandidateKey{groupID: target.GroupID, entryID: target.EntryID}
	if _, duplicate := accumulator.candidates[key]; duplicate {
		return
	}
	accumulator.candidates[key] = struct{}{}
	accumulator.groups[target.GroupID] = struct{}{}
	view, hasRuntime := runtimeByKey[state.RouteEntryKey{
		GroupID: target.GroupID, EntryID: target.EntryID,
	}]
	if !hasRuntime {
		return
	}
	switch view.RuntimeState(observedAt) {
	case state.EntryRuntimeCooldown:
		accumulator.cooled++
	case state.EntryRuntimeBlacklisted:
		accumulator.blacklist++
	}
}

func mapModelRouteScheduleIndex(
	items map[string]map[scheduleIndexContext]*scheduleIndexAccumulator,
) modelRouteScheduleIndexResponse {
	result := modelRouteScheduleIndexResponse{
		Items: make([]modelRouteScheduleIndexItem, 0, len(items)),
	}
	for external, contexts := range items {
		var selectedContext scheduleIndexContext
		var selected *scheduleIndexAccumulator
		for context, accumulator := range contexts {
			if selected == nil || preferScheduleContext(context.protocol, selectedContext.protocol) ||
				(context.protocol == selectedContext.protocol && string(context.operation) < string(selectedContext.operation)) {
				selectedContext = context
				selected = accumulator
			}
		}
		result.Items = append(result.Items, modelRouteScheduleIndexItem{
			ExternalModel:         external,
			Protocol:              selectedContext.protocol,
			Operation:             selectedContext.operation,
			CandidateCount:        len(selected.candidates),
			GroupCount:            len(selected.groups),
			CooledCandidates:      selected.cooled,
			BlacklistedCandidates: selected.blacklist,
		})
	}
	sort.Slice(result.Items, func(i, j int) bool {
		return result.Items[i].ExternalModel < result.Items[j].ExternalModel
	})
	return result
}
