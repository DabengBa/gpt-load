package state

import (
	"fmt"

	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/protocol"
)

func compileGroupView(
	input CompileInput,
	runtimeSettings RuntimeSettings,
	group GroupConfig,
) (GroupView, error) {
	resolved, err := ResolveGroupRuntimeSettings(runtimeSettings, group.Settings)
	if err != nil {
		return GroupView{}, fmt.Errorf("compile group %d settings: %w", group.ID, err)
	}
	groupProxy, err := outboundproxy.Resolve(nil, group.Proxy, input.GlobalProxy, input.EnvironmentProxy)
	if err != nil {
		return GroupView{}, fmt.Errorf("compile group %d proxy: %w", group.ID, err)
	}
	view := GroupView{
		ID:                                    group.ID,
		Name:                                  group.Name,
		Models:                                cloneModelConfigs(group.Models),
		Timeouts:                              resolved.Timeouts,
		HeaderRules:                           resolved.HeaderRules,
		BlacklistThreshold:                    resolved.BlacklistThreshold,
		AffinityEnabled:                       resolved.AffinityEnabled,
		ResponsesWebsocketEnabled:             resolved.ResponsesWebsocketEnabled,
		ResponsesReasoningStatusFilterEnabled: resolved.ResponsesReasoningStatusFilterEnabled,
		Proxy:                                 groupProxy,
		ParameterOverrides:                    resolved.ParameterOverrides,
		ModelBreakerByEntry:                   make(map[uint]map[string]*EntryCircuitBreaker),
	}
	for _, model := range group.Models {
		if model.CircuitBreaker == nil {
			continue
		}
		if view.ModelBreakerByEntry[group.ID] == nil {
			view.ModelBreakerByEntry[group.ID] = make(map[string]*EntryCircuitBreaker)
		}
		external := ExternalModelName(model.ID, model.Alias)
		entryID := routeEntryIdentity(external, model)
		view.ModelBreakerByEntry[group.ID][entryID] = cloneEntryCircuitBreaker(model.CircuitBreaker)
	}
	params, err := input.ChannelRegistry.ValidateParams(group.ChannelID, group.Params)
	if err != nil {
		return GroupView{}, fmt.Errorf("compile group %d params: %w", group.ID, err)
	}
	target, err := input.ChannelRegistry.Resolve(group.ChannelID, group.Params)
	if err != nil {
		return GroupView{}, fmt.Errorf("compile group %d channel: %w", group.ID, err)
	}
	descriptor, _ := input.ChannelRegistry.Get(group.ChannelID)
	view.ChannelID = group.ChannelID
	view.Params = params.CanonicalJSON()
	view.ResolvedTarget = cloneResolvedTarget(target)
	view.ClientProtocols = append([]protocol.Protocol(nil), descriptor.ClientProtocols...)
	return view, nil
}
