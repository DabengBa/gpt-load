package loader

import (
	"fmt"

	"gpt-load/internal/channel"
)

func suppliedChannelRegistry(registries []*channel.Registry) *channel.Registry {
	for _, registry := range registries {
		if registry != nil {
			return registry
		}
	}
	return nil
}

func selectChannelRegistry(registries []*channel.Registry) (*channel.Registry, error) {
	if registry := suppliedChannelRegistry(registries); registry != nil {
		return registry, nil
	}
	registry, err := channel.CompileRegistry()
	if err != nil {
		return nil, fmt.Errorf("compile channel registry: %w", err)
	}
	return registry, nil
}
