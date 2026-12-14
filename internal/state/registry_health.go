package state

import (
	"strings"
	"time"
)

func (r *CredentialRegistry) SetEntryCooldownWithChange(key RouteEntryKey, until time.Time) (bool, bool) {
	return r.SetEntryCooldownForEntry(key.GroupID, key.EntryID, until)
}

func (r *CredentialRegistry) SetEntryCooldownForEntry(
	groupID uint,
	entryID string,
	until time.Time,
) (bool, bool) {
	key := RouteEntryKey{GroupID: groupID, EntryID: strings.TrimSpace(entryID)}
	if key.GroupID == 0 || key.EntryID == "" || until.IsZero() {
		return false, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	state := r.entryRuntimeLocked(key)
	if !until.After(state.CooldownUntil) {
		return true, false
	}
	state.CooldownUntil = until
	state.FailureVersion++
	return true, true
}

func (r *CredentialRegistry) SetEntryBlacklisted(key RouteEntryKey) bool {
	exists, _ := r.SetEntryBlacklistedWithChange(key)
	return exists
}

func (r *CredentialRegistry) SetEntryBlacklistedWithChange(key RouteEntryKey) (bool, bool) {
	return r.SetEntryBlacklistedForEntry(key.GroupID, key.EntryID)
}

func (r *CredentialRegistry) SetEntryBlacklistedForEntry(groupID uint, entryID string) (bool, bool) {
	key := RouteEntryKey{GroupID: groupID, EntryID: strings.TrimSpace(entryID)}
	if key.GroupID == 0 || key.EntryID == "" {
		return false, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	state := r.entryRuntimeLocked(key)
	if state.Blacklisted {
		return true, false
	}
	state.Blacklisted = true
	state.FailureVersion++
	return true, true
}

// SetEntryBlacklistReleaseAt schedules the local-only release of an already
// blacklisted route entry. A zero or non-blacklisted target is ignored, and an
// existing deadline is never overwritten by a stale writer.
func (r *CredentialRegistry) SetEntryBlacklistReleaseAt(
	groupID uint,
	entryID string,
	releaseAt time.Time,
) bool {
	key := RouteEntryKey{GroupID: groupID, EntryID: strings.TrimSpace(entryID)}
	if key.GroupID == 0 || key.EntryID == "" || releaseAt.IsZero() {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	state, exists := r.entryRuntime[key]
	if !exists || !state.Blacklisted || !state.BlacklistReleaseAt.IsZero() {
		return false
	}
	state.BlacklistReleaseAt = releaseAt
	state.FailureVersion++
	return true
}

func (r *CredentialRegistry) IncrEntryFailure(key RouteEntryKey) (int, bool) {
	return r.IncrEntryFailureForEntry(key.GroupID, key.EntryID)
}

// RecordEntryFailureWithBlacklist applies one route-entry failure, its
// threshold transition and its local release deadline under the registry lock.
// A repeated failure while blacklisted refreshes the deadline intentionally so
// maintenance cannot release the newly recorded failure.
func (r *CredentialRegistry) RecordEntryFailureWithBlacklist(
	groupID uint,
	entryID string,
	threshold int,
	releaseAt time.Time,
) (count int, exists bool, becameBlacklisted bool) {
	key := RouteEntryKey{GroupID: groupID, EntryID: strings.TrimSpace(entryID)}
	if key.GroupID == 0 || key.EntryID == "" {
		return 0, false, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	state := r.entryRuntimeLocked(key)
	state.FailureCount++
	state.FailureVersion++
	if threshold <= 0 || state.FailureCount < threshold {
		return state.FailureCount, true, false
	}
	if !state.Blacklisted {
		state.Blacklisted = true
		state.FailureVersion++
		becameBlacklisted = true
	}
	if !releaseAt.IsZero() && !state.BlacklistReleaseAt.Equal(releaseAt) {
		state.BlacklistReleaseAt = releaseAt
		state.FailureVersion++
	}
	return state.FailureCount, true, becameBlacklisted
}

func (r *CredentialRegistry) ClearEntryFailure(key RouteEntryKey) bool {
	return r.ClearEntryFailureForEntry(key.GroupID, key.EntryID)
}

func (r *CredentialRegistry) RecoverEntry(key RouteEntryKey) bool {
	return r.RecoverEntryForEntry(key.GroupID, key.EntryID)
}

func (r *CredentialRegistry) IncrEntryFailureForEntry(groupID uint, entryID string) (int, bool) {
	key := RouteEntryKey{GroupID: groupID, EntryID: strings.TrimSpace(entryID)}
	if key.GroupID == 0 || key.EntryID == "" {
		return 0, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	state := r.entryRuntimeLocked(key)
	state.FailureCount++
	state.FailureVersion++
	return state.FailureCount, true
}

func (r *CredentialRegistry) ClearEntryFailureForEntry(groupID uint, entryID string) bool {
	key := RouteEntryKey{GroupID: groupID, EntryID: strings.TrimSpace(entryID)}
	if key.GroupID == 0 || key.EntryID == "" {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	state, exists := r.entryRuntime[key]
	if !exists {
		return true
	}
	if state.FailureCount != 0 {
		state.FailureCount = 0
		state.FailureVersion++
	}
	return true
}

func (r *CredentialRegistry) RecoverEntryForEntry(groupID uint, entryID string) bool {
	key := RouteEntryKey{GroupID: groupID, EntryID: strings.TrimSpace(entryID)}
	if key.GroupID == 0 || key.EntryID == "" {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	state, exists := r.entryRuntime[key]
	if !exists {
		return true
	}
	if state.Blacklisted || state.FailureCount != 0 || !state.CooldownUntil.IsZero() {
		state.Blacklisted = false
		state.BlacklistReleaseAt = time.Time{}
		state.FailureCount = 0
		state.CooldownUntil = time.Time{}
		state.FailureVersion++
	}
	return true
}

// RecoverEntryIfVersionMatch restores a tested route entry only while its
// failure version still matches the caller's observed view. A stale entry view
// therefore cannot clear a newer failure, blacklist or release deadline.
func (r *CredentialRegistry) RecoverEntryIfVersionMatch(
	groupID uint,
	entryID string,
	expectedVersion uint64,
) bool {
	key := RouteEntryKey{GroupID: groupID, EntryID: strings.TrimSpace(entryID)}
	if key.GroupID == 0 || key.EntryID == "" {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	state, exists := r.entryRuntime[key]
	if !exists || state.FailureVersion != expectedVersion {
		return false
	}
	if state.Blacklisted || state.FailureCount != 0 || !state.CooldownUntil.IsZero() {
		state.Blacklisted = false
		state.BlacklistReleaseAt = time.Time{}
		state.FailureCount = 0
		state.CooldownUntil = time.Time{}
		state.FailureVersion++
	}
	return true
}

// ReleaseExpiredBlacklists applies scheduled blacklist releases for
// credentials and route entries whose local deadline has passed. It performs
// registry-memory changes only: no upstream request, probe, usage accounting or
// recovery network flow is triggered. Provider cooldown deadlines are left
// untouched, and a credential that is not ready stays blacklisted until a later
// maintenance run observes it ready.
func (r *CredentialRegistry) ReleaseExpiredBlacklists(
	now time.Time,
	onCredentialReleased ...func(uint),
) (credentials int, entries int) {
	r.mu.Lock()
	releasedCredentialIDs := make([]uint, 0)
	for _, bucket := range r.buckets {
		for _, entry := range bucket {
			if !entry.Blacklisted || entry.BlacklistReleaseAt.IsZero() ||
				entry.BlacklistReleaseAt.After(now) {
				continue
			}
			entry.Blacklisted = false
			entry.RecoveryAfter = entry.BlacklistReleaseAt
			entry.BlacklistReleaseAt = time.Time{}
			entry.FailureCount = 0
			entry.FailureGeneration++
			credentials++
			releasedCredentialIDs = append(releasedCredentialIDs, entry.ID)
		}
	}
	for _, state := range r.entryRuntime {
		if !state.Blacklisted || state.BlacklistReleaseAt.IsZero() ||
			state.BlacklistReleaseAt.After(now) {
			continue
		}
		state.Blacklisted = false
		state.RecoveryAfter = state.BlacklistReleaseAt
		state.BlacklistReleaseAt = time.Time{}
		state.FailureCount = 0
		state.FailureVersion++
		entries++
	}
	r.mu.Unlock()

	if len(onCredentialReleased) > 0 && onCredentialReleased[0] != nil {
		for _, credentialID := range releasedCredentialIDs {
			onCredentialReleased[0](credentialID)
		}
	}
	return credentials, entries
}

func (r *CredentialRegistry) ClearExpiredEntryCooldowns(now time.Time) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	cleared := 0
	for key, state := range r.entryRuntime {
		if state.CooldownUntil.IsZero() || state.CooldownUntil.After(now) {
			continue
		}
		state.CooldownUntil = time.Time{}
		state.FailureVersion++
		if !state.Blacklisted && state.FailureCount == 0 {
			delete(r.entryRuntime, key)
		}
		cleared++
	}
	return cleared
}

// ApplyQuotaWindows publishes the tightest account-scope remaining ratio
// derived from windows to the management-plane health display, or clears it
// when no account-scope window carries both a usable ratio and a reset time.
// It is shared by the active and passive credential observation writers so
// both pick the same bottleneck window using one rule.

func (r *CredentialRegistry) SetCooldown(credentialID uint, until time.Time) bool {
	exists, _ := r.SetCooldownWithChange(credentialID, until)
	return exists
}

// CredentialCooldownUntil returns the current runtime cooldown deadline for a
// credential without exposing its secret-bearing registry entry.
func (r *CredentialRegistry) CredentialCooldownUntil(credentialID uint) (time.Time, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return time.Time{}, false
	}
	return entry.CooldownUntil, true
}

// ClearCooldownIfMatch clears only the runtime cooldown observed by a caller.
// A newer concurrent cooldown is preserved.
func (r *CredentialRegistry) ClearCooldownIfMatch(credentialID uint, expected time.Time) bool {
	if expected.IsZero() {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok || !entry.CooldownUntil.Equal(expected) {
		return false
	}
	entry.CooldownUntil = time.Time{}
	entry.FailureGeneration++
	return true
}

func (r *CredentialRegistry) SetCooldownWithChange(credentialID uint, until time.Time) (bool, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return false, false
	}
	if !until.After(entry.CooldownUntil) {
		return true, false
	}
	entry.CooldownUntil = until
	// 冷却已触发：余额不足连续段到此结束，窗口结束后重新开始计数。
	entry.resetBillingStreakLocked()
	entry.FailureGeneration++
	return true, true
}
