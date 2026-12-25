package scheduler

import (
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

func normalizeQuery(query Query) normalizedQuery {
	clientProtocol := query.ClientProtocol
	operation := query.Operation
	if operation == "" {
		switch clientProtocol {
		case protocol.OpenAIImages:
			// Images endpoints always select generate or edit explicitly. Keep an
			// omitted operation invalid instead of silently changing the action.
		case protocol.OpenAIResponses:
			if query.ExternalModel == nil {
				operation = execution.OperationResponsesRetrieve
			} else {
				operation = execution.OperationResponsesCreate
			}
		default:
			operation = execution.OperationChatCompletion
		}
	}
	return normalizedQuery{
		clientProtocol:           clientProtocol,
		operation:                operation,
		routeRequirement:         query.RouteRequirement.Normalize(),
		responsesStorePreference: query.ResponsesStorePreference,
		responsesWebsocket:       cloneWebsocketCapabilities(query.ResponsesWebsocket),
		externalModel:            cloneString(query.ExternalModel),
		permissionModel:          cloneString(query.PermissionModel),
		accessKey:                query.AccessKey,
		allowedCredentialIDs:     cloneAllowedCredentialIDs(query),
	}
}

func cloneWebsocketCapabilities(value *execution.WebsocketCapabilities) *execution.WebsocketCapabilities {
	if value == nil {
		return nil
	}
	copy := *value
	return &copy
}

func newSelection(credential state.CredentialMeta, target candidateTarget) Selection {
	upstreamModelID := optionalModel(target.target.UpstreamModelID)
	resolvedTarget := target.target.ResolvedTarget
	resolvedTarget.TargetConfig = append([]byte(nil), resolvedTarget.TargetConfig...)
	return Selection{
		CredentialID:             credential.ID,
		GroupID:                  credential.GroupID,
		ChannelID:                resolvedTarget.ChannelID,
		ResolvedTarget:           resolvedTarget,
		RouteMode:                target.target.Mode,
		UpstreamModelID:          upstreamModelID,
		EntryID:                  target.target.EntryID,
		Group:                    cloneGroupView(target.group),
		ResponsesStoreDowngraded: target.responsesStoreDowngraded,
	}
}

func optionalModel(value string) *string {
	if value == "" {
		return nil
	}
	return cloneString(&value)
}

func filterTargetsWithReason(
	snapshot *state.ConfigSnapshot,
	query Query,
) ([]candidateTarget, ReasonCode) {
	targets, staticReason, _ := filterTargetsWithReasons(snapshot, query)
	return targets, staticReason
}

func filterTargetsWithReasons(
	snapshot *state.ConfigSnapshot,
	query Query,
) ([]candidateTarget, ReasonCode, map[ReasonCode]int) {
	if snapshot == nil {
		return nil, "", nil
	}
	decisions, staticReason, err := evaluateTargets(
		snapshot,
		snapshot.ExecutionCandidates,
		normalizeQuery(query),
	)
	if err != nil {
		return nil, "", nil
	}
	var excluded map[ReasonCode]int
	recordExcluded := func(code ReasonCode) {
		if code == "" {
			return
		}
		if excluded == nil {
			excluded = make(map[ReasonCode]int)
		}
		excluded[code]++
	}
	targets := make([]candidateTarget, 0, len(decisions))
	for _, decision := range decisions {
		if !decision.included {
			recordExcluded(decision.reason)
			continue
		}
		group, exists := snapshot.Groups[decision.target.GroupID]
		if !exists {
			continue
		}
		targets = append(targets, candidateTarget{
			target:                   cloneRouteTarget(decision.target),
			group:                    group,
			responsesStoreDowngraded: decision.responsesStoreDowngraded,
		})
	}
	filtered := make([]candidateTarget, 0, len(targets))
	for _, target := range targets {
		if queryRequiredRouteMatches(query, target.target) {
			filtered = append(filtered, target)
		} else {
			recordExcluded(ReasonNoRouteTarget)
		}
	}
	return filtered, staticReason, excluded
}

// queryRequiredRouteMatches applies the mandatory route identity carried by
// ownership-scoped requests. A missing required entry is treated as an empty
// candidate set, never as permission to fall back to the preferred route.
func queryRequiredRouteMatches(query Query, target state.RouteTarget) bool {
	if query.RequiredEntryID == "" {
		return true
	}
	return target.EntryID == query.RequiredEntryID &&
		target.UpstreamModelID == query.RequiredUpstreamModel
}

func cloneRouteTarget(target state.RouteTarget) state.RouteTarget {
	target.ResolvedTarget.TargetConfig = append([]byte(nil), target.ResolvedTarget.TargetConfig...)
	return target
}

func cloneGroupView(group state.GroupView) state.GroupView {
	group.Params = append([]byte(nil), group.Params...)
	group.ClientProtocols = append([]protocol.Protocol(nil), group.ClientProtocols...)
	group.Models = append([]state.ModelConfig(nil), group.Models...)
	group.HeaderRules.Set = cloneStringMap(group.HeaderRules.Set)
	group.HeaderRules.Default = cloneStringMap(group.HeaderRules.Default)
	group.HeaderRules.Remove = append([]string(nil), group.HeaderRules.Remove...)
	group.ResolvedTarget.TargetConfig = append([]byte(nil), group.ResolvedTarget.TargetConfig...)
	group.ParameterOverrides = group.ParameterOverrides.Clone()
	return group
}

func cloneStringMap(source map[string]string) map[string]string {
	if source == nil {
		return nil
	}
	cloned := make(map[string]string, len(source))
	for key, value := range source {
		cloned[key] = value
	}
	return cloned
}

func cloneString(value *string) *string {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}
