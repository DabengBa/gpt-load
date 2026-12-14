package state

import (
	"fmt"
	"slices"
	"sort"
	"strings"
	"time"
)

func (r *CredentialRegistry) validateGroupCredentialIDsLocked(groupID uint, credentialIDs []uint) error {
	if groupID == 0 {
		return fmt.Errorf("group id is required")
	}
	if len(credentialIDs) == 0 {
		return fmt.Errorf("credential ids are required")
	}
	seen := make(map[uint]struct{}, len(credentialIDs))
	for _, credentialID := range credentialIDs {
		if credentialID == 0 {
			return fmt.Errorf("credential id is required")
		}
		if _, duplicate := seen[credentialID]; duplicate {
			return fmt.Errorf("duplicate credential id %d", credentialID)
		}
		seen[credentialID] = struct{}{}
		actualGroupID, exists := r.credentialGroups[credentialID]
		if !exists {
			return fmt.Errorf("credential %d not found", credentialID)
		}
		if actualGroupID != groupID {
			return fmt.Errorf("credential %d belongs to group %d, want %d", credentialID, actualGroupID, groupID)
		}
		if r.buckets[groupID][credentialID] == nil {
			return fmt.Errorf("credential %d not found in group %d", credentialID, groupID)
		}
	}
	return nil
}

func (r *CredentialRegistry) RemoveGroup(groupID uint) bool {
	if groupID == 0 {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	bucket, exists := r.buckets[groupID]
	if !exists {
		return false
	}
	for credentialID := range bucket {
		delete(r.credentialGroups, credentialID)
	}
	delete(r.buckets, groupID)
	return true
}

// ReplaceCredentialSecretIfMatch publishes one durable secret rotation without
// changing the logical account identity or its runtime health state.
func (r *CredentialRegistry) ReplaceCredentialSecretIfMatch(
	credentialID uint,
	expectedVersion, nextVersion uint64,
	fingerprint, encryptedValue string,
) bool {
	if credentialID == 0 || expectedVersion == 0 ||
		nextVersion <= expectedVersion || strings.TrimSpace(fingerprint) == "" || encryptedValue == "" {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok || entry.Version != expectedVersion {
		return false
	}
	entry.Version = nextVersion
	entry.Fingerprint = fingerprint
	entry.EncryptedValue = encryptedValue
	return true
}

// EncryptedCredentialData returns encrypted credential data for the selected
// stable credential ID. Decryption belongs to the gateway execution boundary.
func (r *CredentialRegistry) EncryptedCredentialData(credentialID uint) (string, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	groupID, ok := r.credentialGroups[credentialID]
	if !ok {
		return "", false
	}
	return r.buckets[groupID][credentialID].EncryptedValue, true
}

func (r *CredentialRegistry) ActiveEncryptedCredentialData(credentialID, expectedGroupID uint) (string, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	groupID, ok := r.credentialGroups[credentialID]
	if !ok || groupID != expectedGroupID {
		return "", false
	}
	entry, ok := r.buckets[groupID][credentialID]
	if !ok {
		return "", false
	}
	return entry.EncryptedValue, true
}

func (r *CredentialRegistry) CaptureActiveCredentialRefs(groupIDs []uint) []CredentialRef {
	selectedGroups := make(map[uint]struct{}, len(groupIDs))
	for _, groupID := range groupIDs {
		if groupID != 0 {
			selectedGroups[groupID] = struct{}{}
		}
	}

	r.mu.RLock()
	refs := make([]CredentialRef, 0, len(selectedGroups))
	for groupID := range selectedGroups {
		bucket := r.buckets[groupID]
		for _, entry := range bucket {
			refs = append(refs, CredentialRef{
				ID: entry.ID, GroupID: entry.GroupID,
				Version: entry.Version, IdentityGeneration: entry.IdentityGeneration,
				Fingerprint: entry.Fingerprint, EncryptedValue: entry.EncryptedValue,
				FailureGeneration: entry.FailureGeneration,
			})
		}
	}
	r.mu.RUnlock()
	sort.Slice(refs, func(i, j int) bool {
		if refs[i].GroupID != refs[j].GroupID {
			return refs[i].GroupID < refs[j].GroupID
		}
		return refs[i].ID < refs[j].ID
	})
	return refs
}

func (r *CredentialRegistry) ActiveEncryptedCredentialDataIfMatch(ref CredentialRef) (string, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	groupID, ok := r.credentialGroups[ref.ID]
	if !ok || groupID != ref.GroupID {
		return "", false
	}
	entry, ok := r.buckets[groupID][ref.ID]
	if !ok ||
		entry.ID != ref.ID ||
		entry.GroupID != ref.GroupID ||
		entry.Version != ref.Version ||
		entry.IdentityGeneration != ref.IdentityGeneration ||
		entry.Fingerprint != ref.Fingerprint ||
		entry.EncryptedValue != ref.EncryptedValue {
		return "", false
	}
	// FailureGeneration is intentionally excluded: failure accounting must not
	// invalidate a request that already captured this key identity.
	return entry.EncryptedValue, true
}

func (r *CredentialRegistry) ActiveCredentialIDs() []uint {
	r.mu.RLock()
	ids := make([]uint, 0, len(r.credentialGroups))
	for _, bucket := range r.buckets {
		for _, entry := range bucket {
			ids = append(ids, entry.ID)
		}
	}
	r.mu.RUnlock()
	slices.Sort(ids)
	return ids
}

// CredentialRef returns one detached durable identity reference, including
// disabled or temporarily unavailable credentials.
func (r *CredentialRegistry) CredentialRef(credentialID uint) (CredentialRef, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return CredentialRef{}, false
	}
	return CredentialRef{
		ID: entry.ID, GroupID: entry.GroupID, Version: entry.Version,
		IdentityGeneration: entry.IdentityGeneration, Fingerprint: entry.Fingerprint,
		EncryptedValue: entry.EncryptedValue, FailureGeneration: entry.FailureGeneration,
	}, true
}

// CollectCredentialCandidates returns currently schedulable credentials.
func (r *CredentialRegistry) CollectCredentialCandidates(groupIDs []uint, excluded func(uint) bool, now time.Time) []CredentialMeta {
	r.mu.RLock()
	metas := make([]CredentialMeta, 0)
	for _, groupID := range groupIDs {
		for _, entry := range r.buckets[groupID] {
			view := runtimeView(entry)
			if view.RuntimeState(now) != CredentialRuntimeAvailable {
				continue
			}

			meta := CredentialMeta{
				ID: view.ID, GroupID: view.GroupID,
				Version: view.Version, IdentityGeneration: view.IdentityGeneration,
			}
			metas = append(metas, meta)
		}
	}
	r.mu.RUnlock()

	filtered := metas[:0]
	for _, meta := range metas {
		if excluded != nil && excluded(meta.ID) {
			continue
		}
		filtered = append(filtered, meta)
	}
	sort.Slice(filtered, func(i, j int) bool {
		if filtered[i].GroupID != filtered[j].GroupID {
			return filtered[i].GroupID < filtered[j].GroupID
		}
		return filtered[i].ID < filtered[j].ID
	})
	return filtered
}

// CollectCredentialProbeCandidates returns credentials that can be explicitly
// tested, including credentials unavailable to normal request scheduling.
func (r *CredentialRegistry) CollectCredentialProbeCandidates(groupIDs []uint, excluded func(uint) bool) []CredentialMeta {
	r.mu.RLock()
	metas := make([]CredentialMeta, 0)
	for _, groupID := range groupIDs {
		for _, entry := range r.buckets[groupID] {
			metas = append(metas, CredentialMeta{ID: entry.ID, GroupID: entry.GroupID, Version: entry.Version, IdentityGeneration: entry.IdentityGeneration})
		}
	}
	r.mu.RUnlock()
	filtered := metas[:0]
	for _, meta := range metas {
		if excluded == nil || !excluded(meta.ID) {
			filtered = append(filtered, meta)
		}
	}
	sort.Slice(filtered, func(i, j int) bool {
		if filtered[i].GroupID != filtered[j].GroupID {
			return filtered[i].GroupID < filtered[j].GroupID
		}
		return filtered[i].ID < filtered[j].ID
	})
	return filtered
}

// CredentialCountsByGroup returns configured credential cardinality before
// runtime health filtering. Scheduler uses it to reject invalid persisted
// multi-credential groups even when only one credential is currently ready.
func (r *CredentialRegistry) CredentialCountsByGroup(groupIDs []uint) map[uint]int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	counts := make(map[uint]int, len(groupIDs))
	for _, groupID := range groupIDs {
		counts[groupID] = len(r.buckets[groupID])
	}
	return counts
}

// EntryRuntime returns one detached, secret-free route-entry health view.
func (r *CredentialRegistry) EntryRuntime(key RouteEntryKey, now time.Time) (EntryRuntimeView, bool) {
	key.EntryID = strings.TrimSpace(key.EntryID)
	if key.GroupID == 0 || key.EntryID == "" {
		return EntryRuntimeView{}, false
	}
	r.mu.RLock()
	state, exists := r.entryRuntime[key]
	if !exists {
		r.mu.RUnlock()
		return EntryRuntimeView{Key: key}, false
	}
	view := EntryRuntimeView{
		Key:           state.RouteEntryKey,
		RecoveryAfter: state.RecoveryAfter, CooldownUntil: state.CooldownUntil,
		Blacklisted:        state.Blacklisted,
		BlacklistReleaseAt: state.BlacklistReleaseAt,
		FailureCount:       state.FailureCount,
		FailureVersion:     state.FailureVersion,
	}
	r.mu.RUnlock()
	return view, true
}

// EntryRuntimeSnapshot returns detached, sorted, secret-free route-entry state.
func (r *CredentialRegistry) EntryRuntimeSnapshot() []EntryRuntimeView {
	r.mu.RLock()
	views := make([]EntryRuntimeView, 0, len(r.entryRuntime))
	for _, state := range r.entryRuntime {
		views = append(views, EntryRuntimeView{
			Key:           state.RouteEntryKey,
			RecoveryAfter: state.RecoveryAfter, CooldownUntil: state.CooldownUntil,
			Blacklisted:        state.Blacklisted,
			BlacklistReleaseAt: state.BlacklistReleaseAt,
			FailureCount:       state.FailureCount,
			FailureVersion:     state.FailureVersion,
		})
	}
	r.mu.RUnlock()
	sort.Slice(views, func(i, j int) bool {
		if views[i].Key.GroupID != views[j].Key.GroupID {
			return views[i].Key.GroupID < views[j].Key.GroupID
		}
		return views[i].Key.EntryID < views[j].Key.EntryID
	})
	return views
}

func (r *CredentialRegistry) entryRuntimeLocked(key RouteEntryKey) *routeEntryRuntime {
	if r.entryRuntime == nil {
		r.entryRuntime = make(map[RouteEntryKey]*routeEntryRuntime)
	}
	state := r.entryRuntime[key]
	if state == nil {
		state = &routeEntryRuntime{RouteEntryKey: key}
		r.entryRuntime[key] = state
	}
	return state
}

func (r *CredentialRegistry) SetEntryCooldown(key RouteEntryKey, until time.Time) bool {
	exists, _ := r.SetEntryCooldownWithChange(key, until)
	return exists
}
