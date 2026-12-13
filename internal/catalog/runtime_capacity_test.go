package catalog

import "testing"

func TestRuntimeLimitsForCapacityClonesOnlyRequestedBoundary(t *testing.T) {
	runtime := &Runtime{}
	identities := []ModelIdentity{
		{ProviderID: "provider", ModelID: "one"},
		{ProviderID: "", ModelID: "one"},
		{ProviderID: "provider", ModelID: ""},
		{ProviderID: "provider", ModelID: "missing"},
		{ProviderID: "provider", ModelID: "one"},
	}
	if got := runtime.LimitsForCapacity(identities); got != nil {
		t.Fatalf("nil generation = %#v", got)
	}
	runtime.Publish(&Snapshot{Providers: map[string]Provider{
		"provider": {Models: map[string]Model{
			"one": {Metadata: ModelMetadata{
				Description: "private", Limits: ModelLimits{Context: cloneInt64Value(123), Input: cloneInt64Value(456)},
			}},
			"two": {Metadata: ModelMetadata{Limits: ModelLimits{Context: cloneInt64Value(999)}}},
		}},
	}})
	result := runtime.LimitsForCapacity(identities)
	if len(result.Providers) != 1 || len(result.Providers["provider"].Models) != 1 {
		t.Fatalf("result = %#v", result)
	}
	model := result.Providers["provider"].Models["one"]
	if model.ID != "" || model.Name != "" || model.Metadata.Description != "" || model.Cost != nil {
		t.Fatalf("unrelated metadata copied: %#v", model)
	}
	if model.Metadata.Limits.Context == nil || *model.Metadata.Limits.Context != 123 ||
		model.Metadata.Limits.Input == nil || *model.Metadata.Limits.Input != 456 ||
		model.Metadata.Limits.Output != nil {
		t.Fatalf("limits = %#v", model.Metadata.Limits)
	}
	*model.Metadata.Limits.Context = 321
	fresh := runtime.LimitsForCapacity(identities).Providers["provider"].Models["one"].Metadata.Limits
	if fresh.Context == nil || *fresh.Context != 123 {
		t.Fatalf("caller mutation leaked: %#v", fresh)
	}
	if got := (*Runtime)(nil).LimitsForCapacity(identities); got != nil {
		t.Fatalf("nil runtime = %#v", got)
	}
}

func TestRuntimeLimitsForCapacityUsesOneGeneration(t *testing.T) {
	runtime := &Runtime{}
	runtime.Publish(&Snapshot{Providers: map[string]Provider{
		"provider": {Models: map[string]Model{
			"one": {Metadata: ModelMetadata{Limits: ModelLimits{Context: cloneInt64Value(456)}}},
		}},
	}})
	identities := []ModelIdentity{{ProviderID: "provider", ModelID: "one"}}
	for range 32 {
		result := runtime.LimitsForCapacity(identities)
		got := result.Providers["provider"].Models["one"].Metadata.Limits.Context
		if got == nil || *got != 456 {
			t.Fatalf("mixed generation = %v", got)
		}
	}
}

func cloneInt64Value(value int64) *int64 { return &value }
