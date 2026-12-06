package channel

// Metadata contains declaration-only fields for display and identity checks.
// Runtime routing still requires a successfully compiled Registry.
type Metadata struct {
	Name              string
	Mark              string
	Icon              string
	CatalogProviderID string
}

// BuiltInMetadata looks up immutable identifying fields in built-in declarations.
func BuiltInMetadata(id ID) (Metadata, bool) {
	for _, module := range builtInModules() {
		definition := module.Definition
		if ID(definition.ID) == id {
			return Metadata{Name: definition.Name, Mark: definition.Mark, Icon: definition.Icon, CatalogProviderID: definition.Provider.CatalogProviderID}, true
		}
	}
	return Metadata{}, false
}

// BuiltInCatalogProviderID returns the declared catalog mapping for a known channel.
func BuiltInCatalogProviderID(id ID) (string, bool) {
	metadata, ok := BuiltInMetadata(id)
	return metadata.CatalogProviderID, ok
}
