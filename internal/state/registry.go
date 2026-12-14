package state

import (
	"fmt"
	"strings"
	"sync"
	"time"
)

type CredentialEntry struct {
	ID                 uint
	GroupID            uint
	Version            uint64
	IdentityGeneration uint64
	Fingerprint        string
	RecoveryAfter      time.Time
	CooldownUntil      time.Time
	Blacklisted        bool
	BlacklistReleaseAt time.Time
	FailureCount       int
	FailureGeneration  uint64
	EncryptedValue     string
	// BillingStreak counts the credential's consecutive insufficient-balance
	// failures. Any other attempt outcome clears it; a credential cooldown that
	// actually lands clears it too, so the streak restarts after the window.
	BillingStreak int
}

type CredentialMeta struct {
	ID                 uint
	GroupID            uint
	Version            uint64
	IdentityGeneration uint64
}

type CredentialRef struct {
	ID                 uint
	GroupID            uint
	Version            uint64
	IdentityGeneration uint64
	Fingerprint        string
	EncryptedValue     string
	FailureGeneration  uint64
}

// RouteEntryKey identifies one in-memory route-entry health state by its
// route-entry identity (design §2: real entry_id or the process-local derived
// identity for entries that were never backfilled). It is kept separate from
// CredentialEntry so entry health can never be persisted as part of credential
// configuration.
type RouteEntryKey struct {
	GroupID uint
	EntryID string
}

// EntryRuntimeState describes the current availability of one route entry.
type EntryRuntimeState string

const (
	EntryRuntimeAvailable   EntryRuntimeState = "available"
	EntryRuntimeBlacklisted EntryRuntimeState = "blacklisted"
	EntryRuntimeCooldown    EntryRuntimeState = "cooldown"
)

// EntryRuntimeView is a secret-free snapshot of one route-entry health state.
type EntryRuntimeView struct {
	Key                RouteEntryKey
	RecoveryAfter      time.Time
	CooldownUntil      time.Time
	Blacklisted        bool
	BlacklistReleaseAt time.Time
	FailureCount       int
	FailureVersion     uint64
}

func (view EntryRuntimeView) RuntimeState(now time.Time) EntryRuntimeState {
	if view.Blacklisted {
		return EntryRuntimeBlacklisted
	}
	if view.CooldownUntil.After(now) {
		return EntryRuntimeCooldown
	}
	return EntryRuntimeAvailable
}

type routeEntryRuntime struct {
	RouteEntryKey
	RecoveryAfter      time.Time
	CooldownUntil      time.Time
	Blacklisted        bool
	BlacklistReleaseAt time.Time
	FailureCount       int
	FailureVersion     uint64
}

type EntryRuntimeKey = RouteEntryKey

type EntryRuntimeSource interface {
	EntryRuntime(key RouteEntryKey, now time.Time) (EntryRuntimeView, bool)
}

type CredentialRegistry struct {
	mu               sync.RWMutex
	buckets          map[uint]map[uint]*CredentialEntry
	credentialGroups map[uint]uint
	entryRuntime     map[RouteEntryKey]*routeEntryRuntime
}

func NewCredentialRegistry() *CredentialRegistry {
	return &CredentialRegistry{
		buckets:          make(map[uint]map[uint]*CredentialEntry),
		credentialGroups: make(map[uint]uint),
		entryRuntime:     make(map[RouteEntryKey]*routeEntryRuntime),
	}
}

func ValidateCredentialEntries(entries []CredentialEntry) error {
	seen := make(map[uint]struct{}, len(entries))
	groups := make(map[uint]struct{}, len(entries))
	for _, entry := range entries {
		if entry.ID == 0 {
			return fmt.Errorf("credential id is required")
		}
		if entry.GroupID == 0 {
			return fmt.Errorf("credential %d group id is required", entry.ID)
		}
		if _, exists := groups[entry.GroupID]; exists {
			return fmt.Errorf("group %d must have at most one credential", entry.GroupID)
		}
		groups[entry.GroupID] = struct{}{}
		if entry.EncryptedValue == "" {
			return fmt.Errorf("credential %d encrypted value is required", entry.ID)
		}
		if entry.Version == 0 {
			return fmt.Errorf("credential %d version is required", entry.ID)
		}
		if entry.IdentityGeneration == 0 {
			return fmt.Errorf("credential %d identity generation is required", entry.ID)
		}
		if strings.TrimSpace(entry.Fingerprint) == "" {
			return fmt.Errorf("credential %d fingerprint is required", entry.ID)
		}
		if _, duplicate := seen[entry.ID]; duplicate {
			return fmt.Errorf("duplicate credential id %d", entry.ID)
		}
		seen[entry.ID] = struct{}{}
	}
	return nil
}

func (r *CredentialRegistry) ReplaceCredentials(entries []CredentialEntry) error {
	if err := ValidateCredentialEntries(entries); err != nil {
		return err
	}

	buckets := make(map[uint]map[uint]*CredentialEntry)
	credentialGroups := make(map[uint]uint, len(entries))
	for _, entry := range entries {
		if buckets[entry.GroupID] == nil {
			buckets[entry.GroupID] = make(map[uint]*CredentialEntry)
		}
		cloned := cloneCredentialEntry(entry)
		buckets[entry.GroupID][entry.ID] = &cloned
		credentialGroups[entry.ID] = entry.GroupID
	}

	r.mu.Lock()
	r.buckets = buckets
	r.credentialGroups = credentialGroups
	r.mu.Unlock()
	return nil
}

func (r *CredentialRegistry) ApplyCredentialImport(groupID uint, entries []CredentialEntry) error {
	if groupID == 0 {
		return fmt.Errorf("group id is required")
	}
	if len(entries) != 1 {
		return fmt.Errorf("group %d must have exactly one credential", groupID)
	}
	if err := ValidateCredentialEntries(entries); err != nil {
		return err
	}
	for _, entry := range entries {
		if entry.GroupID != groupID {
			return fmt.Errorf("credential %d belongs to group %d, want %d", entry.ID, entry.GroupID, groupID)
		}
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	for _, entry := range entries {
		if existingGroupID, exists := r.credentialGroups[entry.ID]; exists && existingGroupID != groupID {
			return fmt.Errorf("credential %d already belongs to group %d", entry.ID, existingGroupID)
		}
	}
	for existingID := range r.buckets[groupID] {
		if existingID != entries[0].ID {
			return fmt.Errorf("group %d already has credential %d", groupID, existingID)
		}
	}
	for _, entry := range entries {
		if r.buckets[groupID] == nil {
			r.buckets[groupID] = make(map[uint]*CredentialEntry)
		}
		cloned := cloneCredentialEntry(entry)
		r.buckets[groupID][entry.ID] = &cloned
		r.credentialGroups[entry.ID] = groupID
	}
	return nil
}

// SnapshotGroupCredentialEntriesExact returns detached selected entries without
// applying the configuration replacement resets used by cloneCredentialEntry.
func (r *CredentialRegistry) SnapshotGroupCredentialEntriesExact(
	groupID uint,
	credentialIDs []uint,
) ([]CredentialEntry, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if err := r.validateGroupCredentialIDsLocked(groupID, credentialIDs); err != nil {
		return nil, err
	}
	entries := make([]CredentialEntry, 0, len(credentialIDs))
	for _, credentialID := range credentialIDs {
		entries = append(entries, detachCredentialEntryExact(*r.buckets[groupID][credentialID]))
	}
	return entries, nil
}

// RestoreGroupCredentialEntriesExact atomically restores only selected entries,
// including their runtime failure generation. Unselected entries are untouched.
func (r *CredentialRegistry) RestoreGroupCredentialEntriesExact(groupID uint, entries []CredentialEntry) error {
	if groupID == 0 {
		return fmt.Errorf("group id is required")
	}
	if len(entries) != 1 {
		return fmt.Errorf("group %d must have exactly one credential", groupID)
	}
	if err := ValidateCredentialEntries(entries); err != nil {
		return err
	}
	for _, entry := range entries {
		if entry.GroupID != groupID {
			return fmt.Errorf("credential %d belongs to group %d, want %d", entry.ID, entry.GroupID, groupID)
		}
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	for _, entry := range entries {
		if existingGroupID, exists := r.credentialGroups[entry.ID]; exists && existingGroupID != groupID {
			return fmt.Errorf("credential %d already belongs to group %d", entry.ID, existingGroupID)
		}
	}
	for existingID := range r.buckets[groupID] {
		if existingID != entries[0].ID {
			return fmt.Errorf("group %d already has credential %d", groupID, existingID)
		}
	}
	if r.buckets[groupID] == nil {
		r.buckets[groupID] = make(map[uint]*CredentialEntry)
	}
	for _, entry := range entries {
		detached := detachCredentialEntryExact(entry)
		r.buckets[groupID][entry.ID] = &detached
		r.credentialGroups[entry.ID] = groupID
	}
	return nil
}

// MatchesGroup compares the persisted configuration-owned fields for one
// group. Runtime health state is intentionally excluded.
func (r *CredentialRegistry) MatchesGroup(groupID uint, entries []CredentialEntry) bool {
	if groupID == 0 || ValidateCredentialEntries(entries) != nil {
		return false
	}
	for _, entry := range entries {
		if entry.GroupID != groupID {
			return false
		}
	}

	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.matchesGroupLocked(groupID, entries)
}

// ReconcileGroup makes one group match DB truth while preserving runtime
// health state for entries whose persisted configuration is already equal.
func (r *CredentialRegistry) ReconcileGroup(groupID uint, entries []CredentialEntry) (bool, error) {
	if groupID == 0 {
		return false, fmt.Errorf("group id is required")
	}
	if len(entries) > 1 {
		return false, fmt.Errorf("group %d must have at most one credential", groupID)
	}
	if len(entries) == 1 {
		if err := ValidateCredentialEntries(entries); err != nil {
			return false, err
		}
	}
	for _, entry := range entries {
		if entry.GroupID != groupID {
			return false, fmt.Errorf(
				"credential %d belongs to group %d, want %d",
				entry.ID,
				entry.GroupID,
				groupID,
			)
		}
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	for _, entry := range entries {
		if existingGroupID, exists := r.credentialGroups[entry.ID]; exists &&
			existingGroupID != groupID {
			return false, fmt.Errorf(
				"credential %d already belongs to group %d",
				entry.ID,
				existingGroupID,
			)
		}
	}
	if r.matchesGroupLocked(groupID, entries) {
		return false, nil
	}

	previous := r.buckets[groupID]
	next := make(map[uint]*CredentialEntry, len(entries))
	for _, desired := range entries {
		if existing := previous[desired.ID]; existing != nil &&
			samePersistedCredentialConfig(*existing, desired) {
			next[desired.ID] = existing
			continue
		}
		cloned := cloneCredentialEntry(desired)
		next[desired.ID] = &cloned
	}
	for credentialID := range previous {
		delete(r.credentialGroups, credentialID)
	}
	if len(next) == 0 {
		delete(r.buckets, groupID)
	} else {
		r.buckets[groupID] = next
		for credentialID := range next {
			r.credentialGroups[credentialID] = groupID
		}
	}
	return true, nil
}

func (r *CredentialRegistry) matchesGroupLocked(groupID uint, entries []CredentialEntry) bool {
	current := r.buckets[groupID]
	if len(current) != len(entries) {
		return false
	}
	for _, desired := range entries {
		existing := current[desired.ID]
		if existing == nil || !samePersistedCredentialConfig(*existing, desired) {
			return false
		}
	}
	return true
}

func samePersistedCredentialConfig(left, right CredentialEntry) bool {
	return left.ID == right.ID &&
		left.GroupID == right.GroupID &&
		left.Version == right.Version &&
		left.IdentityGeneration == right.IdentityGeneration &&
		left.Fingerprint == right.Fingerprint &&
		left.EncryptedValue == right.EncryptedValue
}

func (r *CredentialRegistry) RemoveCredential(credentialID uint) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	groupID, ok := r.credentialGroups[credentialID]
	if !ok {
		return false
	}
	delete(r.buckets[groupID], credentialID)
	if len(r.buckets[groupID]) == 0 {
		delete(r.buckets, groupID)
	}
	delete(r.credentialGroups, credentialID)
	return true
}

func (r *CredentialRegistry) RemoveGroupCredentials(groupID uint, credentialIDs []uint) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.validateGroupCredentialIDsLocked(groupID, credentialIDs); err != nil {
		return err
	}
	for _, credentialID := range credentialIDs {
		delete(r.buckets[groupID], credentialID)
		delete(r.credentialGroups, credentialID)
	}
	if len(r.buckets[groupID]) == 0 {
		delete(r.buckets, groupID)
	}
	return nil
}
