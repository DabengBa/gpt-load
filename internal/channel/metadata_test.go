package channel

import "testing"

func TestBuiltInMetadataMatchesCompiledRegistry(t *testing.T) {
	registry, err := CompileRegistry()
	if err != nil {
		t.Fatal(err)
	}
	for _, descriptor := range registry.List() {
		metadata, ok := BuiltInMetadata(descriptor.ID)
		if !ok || metadata.Name != descriptor.Name || metadata.Mark != descriptor.Mark || metadata.Icon != descriptor.Icon {
			t.Fatalf("metadata for %q: %+v, %v", descriptor.ID, metadata, ok)
		}
		provider, known := registry.CatalogProviderID(descriptor.ID)
		if !known || metadata.CatalogProviderID != provider {
			t.Fatalf("provider for %q: %+v", descriptor.ID, metadata)
		}
	}
	if _, ok := BuiltInMetadata(ID("not-a-channel")); ok {
		t.Fatal("unknown channel accepted")
	}
}
