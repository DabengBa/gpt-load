package state

import (
	"sort"
	"time"
)

// SetCooldownWithChangeIfVersion updates cooldown only while the credential
// still uses the version that produced the health decision.
func (r *CredentialRegistry) SetCooldownWithChangeIfVersion(
	credentialID uint,
	expectedVersion uint64,
	until time.Time,
) (bool, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok || entry.Version != expectedVersion {
		return false, false
	}
	if !until.After(entry.CooldownUntil) {
		return true, false
	}
	entry.CooldownUntil = until
	entry.resetBillingStreakLocked()
	entry.FailureGeneration++
	return true, true
}

func (r *CredentialRegistry) SetBlacklistedWithChange(credentialID uint) (bool, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return false, false
	}
	if entry.Blacklisted {
		return true, false
	}
	entry.Blacklisted = true
	entry.FailureGeneration++
	return true, true
}

// SetBlacklistReleaseAt schedules the local-only release of an already
// blacklisted credential. A zero or non-blacklisted target is ignored, and an
// existing deadline is never overwritten by a stale writer.
func (r *CredentialRegistry) SetBlacklistReleaseAt(credentialID uint, releaseAt time.Time) bool {
	if credentialID == 0 || releaseAt.IsZero() {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok || !entry.Blacklisted || !entry.BlacklistReleaseAt.IsZero() {
		return false
	}
	entry.BlacklistReleaseAt = releaseAt
	entry.FailureGeneration++
	return true
}

func (r *CredentialRegistry) RestoreRuntimeState(credentialID uint) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return false
	}
	entry.CooldownUntil = time.Time{}
	entry.Blacklisted = false
	entry.BlacklistReleaseAt = time.Time{}
	entry.FailureCount = 0
	entry.FailureGeneration++
	return true
}

func (r *CredentialRegistry) SetBlacklisted(credentialID uint) bool {
	exists, _ := r.SetBlacklistedWithChange(credentialID)
	return exists
}

// RecordFailureWithBlacklist applies one credential failure, its threshold
// transition and its local release deadline under the registry lock.
// Repeated failures while blacklisted refresh the deadline intentionally so
// maintenance cannot release the newly recorded failure.
func (r *CredentialRegistry) RecordFailureWithBlacklist(
	credentialID uint,
	threshold int,
	releaseAt time.Time,
) (count int, exists bool, becameBlacklisted bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return 0, false, false
	}
	entry.FailureCount++
	entry.FailureGeneration++
	// 被记为「其他失败」的结果打断余额不足连续段。
	entry.resetBillingStreakLocked()
	if threshold <= 0 || entry.FailureCount < threshold {
		return entry.FailureCount, true, false
	}
	if !entry.Blacklisted {
		entry.Blacklisted = true
		entry.FailureGeneration++
		becameBlacklisted = true
	}
	if !releaseAt.IsZero() && !entry.BlacklistReleaseAt.Equal(releaseAt) {
		entry.BlacklistReleaseAt = releaseAt
		entry.FailureGeneration++
	}
	return entry.FailureCount, true, becameBlacklisted
}

func (r *CredentialRegistry) IncrFailure(credentialID uint) (int, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return 0, false
	}
	entry.FailureCount++
	entry.resetBillingStreakLocked()
	entry.FailureGeneration++
	return entry.FailureCount, true
}

// RecordBillingFailure counts one insufficient-balance failure and applies the
// cooldown of the reaching failure in a single locked step, so two concurrent
// failures cannot both observe the threshold or land duplicate cooldowns.
// Cooldown is written only while the credential still uses expectedVersion
// (0 accepts any version). A non-zero streak carries the reached count and the
// cooldown wrote changed; an interrupted or missing credential reports
// exists=false.
func (r *CredentialRegistry) RecordBillingFailure(
	credentialID uint,
	expectedVersion uint64,
	threshold int,
	until time.Time,
) (streak int, cooling bool, exists bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return 0, false, false
	}
	if expectedVersion != 0 && entry.Version != expectedVersion {
		return 0, false, false
	}
	entry.BillingStreak++
	if threshold <= 0 || entry.BillingStreak < threshold {
		return entry.BillingStreak, false, true
	}
	if !until.After(entry.CooldownUntil) {
		// 已有更长的冷却，本次不再延长，也不再参与计数。
		return entry.BillingStreak, false, true
	}
	entry.CooldownUntil = until
	entry.BillingStreak = 0
	entry.FailureGeneration++
	return threshold, true, true
}

// ResetBillingStreak marks this attempt as an outcome other than
// insufficient balance: any success, other failure family, or effect-less
// decision breaks the consecutive run.
func (r *CredentialRegistry) ResetBillingStreak(credentialID uint) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return false
	}
	entry.resetBillingStreakLocked()
	return true
}

func (entry *CredentialEntry) resetBillingStreakLocked() {
	entry.BillingStreak = 0
}

func (r *CredentialRegistry) ClearFailure(credentialID uint) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return false
	}
	if entry.FailureCount != 0 {
		entry.FailureCount = 0
		entry.FailureGeneration++
	}
	entry.resetBillingStreakLocked()
	return true
}

func (r *CredentialRegistry) Recover(credentialID uint) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.entryLocked(credentialID)
	if !ok {
		return false
	}
	if entry.Blacklisted || entry.FailureCount != 0 {
		entry.Blacklisted = false
		entry.BlacklistReleaseAt = time.Time{}
		entry.FailureCount = 0
		entry.FailureGeneration++
	}
	entry.resetBillingStreakLocked()
	return true
}

func (r *CredentialRegistry) RecoverIfMatch(ref CredentialRef) bool {
	return r.restoreRuntimeStateIfMatch(ref, nil)
}

// RestoreRuntimeStateIfMatch restores a tested blacklisted credential only
// when both its credential identity and cooldown still match the tested state.
func (r *CredentialRegistry) RestoreRuntimeStateIfMatch(
	ref CredentialRef,
	cooldownUntil time.Time,
) bool {
	return r.restoreRuntimeStateIfMatch(ref, &cooldownUntil)
}

func (r *CredentialRegistry) restoreRuntimeStateIfMatch(
	ref CredentialRef,
	cooldownUntil *time.Time,
) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	groupID, ok := r.credentialGroups[ref.ID]
	if !ok || groupID != ref.GroupID {
		return false
	}
	entry, ok := r.buckets[groupID][ref.ID]
	if !ok || !entry.Blacklisted || entry.GroupID != ref.GroupID ||
		entry.Version != ref.Version ||
		entry.IdentityGeneration != ref.IdentityGeneration ||
		entry.Fingerprint != ref.Fingerprint ||
		entry.EncryptedValue != ref.EncryptedValue ||
		entry.FailureGeneration != ref.FailureGeneration ||
		cooldownUntil != nil && !entry.CooldownUntil.Equal(*cooldownUntil) {
		return false
	}
	if cooldownUntil != nil {
		entry.CooldownUntil = time.Time{}
	}
	entry.Blacklisted = false
	entry.BlacklistReleaseAt = time.Time{}
	entry.FailureCount = 0
	entry.resetBillingStreakLocked()
	entry.FailureGeneration++
	return true
}

func (r *CredentialRegistry) BlacklistedCredentials() []CredentialRef {
	r.mu.RLock()
	refs := make([]CredentialRef, 0)
	for _, bucket := range r.buckets {
		for _, entry := range bucket {
			if !entry.Blacklisted {
				continue
			}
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

func (r *CredentialRegistry) entryLocked(credentialID uint) (*CredentialEntry, bool) {
	groupID, ok := r.credentialGroups[credentialID]
	if !ok {
		return nil, false
	}
	entry, ok := r.buckets[groupID][credentialID]
	return entry, ok
}

func cloneCredentialEntry(entry CredentialEntry) CredentialEntry {
	entry.FailureGeneration = 0
	return entry
}

func detachCredentialEntryExact(entry CredentialEntry) CredentialEntry {
	return entry
}
