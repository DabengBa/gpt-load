package state

import (
	"fmt"
	"net/netip"
	"strings"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/protocol"
)

func validateCompileInput(input CompileInput) error {
	groupIDs := make(map[uint]struct{}, len(input.Groups))
	for _, group := range input.Groups {
		if group.ID == 0 {
			return fmt.Errorf("group id is required")
		}
		if _, duplicate := groupIDs[group.ID]; duplicate {
			return fmt.Errorf("duplicate group id %d", group.ID)
		}
		groupIDs[group.ID] = struct{}{}

		if input.ChannelRegistry == nil {
			return fmt.Errorf("group %d channel registry is required", group.ID)
		}
		if group.ChannelID == "" {
			return fmt.Errorf("group %d channel id is required", group.ID)
		}
		if _, ok := input.ChannelRegistry.Get(group.ChannelID); !ok {
			return fmt.Errorf("group %d has unknown channel %q", group.ID, group.ChannelID)
		}
		if _, err := input.ChannelRegistry.Resolve(group.ChannelID, group.Params); err != nil {
			return fmt.Errorf("group %d channel %q: %w", group.ID, group.ChannelID, err)
		}
		// Route entry rules are the final compile-time validation boundary.
		if err := ValidateModelRouteEntries(fmt.Sprintf("group %d", group.ID), group.Models); err != nil {
			return err
		}
	}
	if err := ValidateTestAliases(input.Groups); err != nil {
		return err
	}

	credentialIDs := make(map[uint]struct{}, len(input.Credentials))
	credentialGroups := make(map[uint]struct{}, len(input.Credentials))
	for _, credential := range input.Credentials {
		if credential.ID == 0 {
			return fmt.Errorf("credential id is required")
		}
		if _, duplicate := credentialIDs[credential.ID]; duplicate {
			return fmt.Errorf("duplicate credential id %d", credential.ID)
		}
		credentialIDs[credential.ID] = struct{}{}
		if credential.GroupID == 0 {
			return fmt.Errorf("credential %d group id is required", credential.ID)
		}
		if _, exists := groupIDs[credential.GroupID]; !exists {
			return fmt.Errorf("credential %d belongs to unknown group %d", credential.ID, credential.GroupID)
		}
		if _, exists := credentialGroups[credential.GroupID]; exists {
			return fmt.Errorf("group %d must have at most one credential", credential.GroupID)
		}
		credentialGroups[credential.GroupID] = struct{}{}
		if credential.Version == 0 {
			return fmt.Errorf("credential %d version is required", credential.ID)
		}
		if credential.IdentityGeneration == 0 {
			return fmt.Errorf("credential %d identity generation is required", credential.ID)
		}
		if strings.TrimSpace(credential.Fingerprint) == "" {
			return fmt.Errorf("credential %d fingerprint is required", credential.ID)
		}
	}
	return validateCompileAccessKeys(input.AccessKeys)
}
func validateCompileAccessKeys(accessKeys []AccessKeyConfig) error {
	accessKeyIDs := make(map[uint]struct{}, len(accessKeys))
	hashes := make(map[string]struct{}, len(accessKeys))
	quotaDefinitions := make(map[uint][]accessquota.Rule)
	for _, accessKey := range accessKeys {
		if accessKey.ID == 0 {
			return fmt.Errorf("access key id is required")
		}
		if _, duplicate := accessKeyIDs[accessKey.ID]; duplicate {
			return fmt.Errorf("duplicate access key id %d", accessKey.ID)
		}
		accessKeyIDs[accessKey.ID] = struct{}{}

		if accessKey.RPMLimit < 0 {
			return fmt.Errorf("access key %d rpm limit must not be negative", accessKey.ID)
		}
		if accessKey.ConcurrencyLimit < 0 {
			return fmt.Errorf("access key %d concurrency limit must not be negative", accessKey.ID)
		}
		if accessKey.ExpiresAtMS != nil &&
			(*accessKey.ExpiresAtMS < 0 || *accessKey.ExpiresAtMS > maxSafeAccessKeyEpochMS) {
			return fmt.Errorf("access key %d expiry must be a safe millisecond value", accessKey.ID)
		}
		if err := validateAllowedPeerCIDRs(accessKey.ID, accessKey.AllowedPeerCIDRs); err != nil {
			return err
		}
		switch accessKey.Status {
		case AccessKeyStatusActive, AccessKeyStatusDisabled:
		default:
			return fmt.Errorf("access key %d has invalid status %q", accessKey.ID, accessKey.Status)
		}
		if strings.TrimSpace(accessKey.KeyHash) == "" {
			return fmt.Errorf("access key %d key hash is required", accessKey.ID)
		}
		if _, duplicate := hashes[accessKey.KeyHash]; duplicate {
			return fmt.Errorf("duplicate access key hash %q", accessKey.KeyHash)
		}
		hashes[accessKey.KeyHash] = struct{}{}
		if err := validateFilterSet(accessKey.ID, accessKey.Filters); err != nil {
			return err
		}
		if len(accessKey.CostLimitRules) > 0 {
			quotaDefinitions[accessKey.ID] = accessKey.CostLimitRules
		}
	}
	if err := accessquota.ValidateDefinitions(quotaDefinitions); err != nil {
		return fmt.Errorf("validate access key cost limit rules: %w", err)
	}
	return nil
}
func validateFilterSet(accessKeyID uint, filters FilterSet) error {
	for p := range filters.Protocols {
		if !p.Valid() {
			return fmt.Errorf("access key %d filter has invalid protocol %q", accessKeyID, p)
		}
	}
	for model := range filters.Models {
		if strings.TrimSpace(model) == "" {
			return fmt.Errorf("access key %d filter model is required", accessKeyID)
		}
	}
	return nil
}
func cloneFilterSet(source FilterSet) FilterSet {
	cloned := FilterSet{}
	if source.Groups != nil {
		cloned.Groups = make(map[uint]struct{}, len(source.Groups))
		for id := range source.Groups {
			cloned.Groups[id] = struct{}{}
		}
	}
	if source.Protocols != nil {
		cloned.Protocols = make(map[protocol.Protocol]struct{}, len(source.Protocols))
		for p := range source.Protocols {
			cloned.Protocols[p] = struct{}{}
		}
	}
	if source.Models != nil {
		cloned.Models = make(map[string]struct{}, len(source.Models))
		for model := range source.Models {
			cloned.Models[model] = struct{}{}
		}
	}
	return cloned
}
func validateAllowedPeerCIDRs(accessKeyID uint, prefixes []netip.Prefix) error {
	if len(prefixes) > 64 {
		return fmt.Errorf("access key %d allowed peer CIDR count exceeds limit", accessKeyID)
	}
	seen := make(map[netip.Prefix]struct{}, len(prefixes))
	for _, prefix := range prefixes {
		if !prefix.IsValid() || prefix.Addr().Zone() != "" || prefix.Addr().Is4In6() || prefix != prefix.Masked() {
			return fmt.Errorf("access key %d has invalid allowed peer CIDR", accessKeyID)
		}
		if _, duplicate := seen[prefix]; duplicate {
			return fmt.Errorf("access key %d has duplicate allowed peer CIDR", accessKeyID)
		}
		seen[prefix] = struct{}{}
	}
	return nil
}
func cloneAccessKeyExpiry(source *int64) *int64 {
	if source == nil {
		return nil
	}
	cloned := *source
	return &cloned
}
func cloneAllowedPeerCIDRs(source []netip.Prefix) []netip.Prefix {
	if source == nil {
		return nil
	}
	return append(make([]netip.Prefix, 0, len(source)), source...)
}
