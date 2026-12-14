package scheduler

import (
	"math/rand"
	"time"

	"gpt-load/internal/state"
)

// RecoveryStatusSource exposes the immutable per-entry recovery decisions
// needed by scheduling. The manager implementation snapshots its state before
// handing it to the scheduler, so ordinary requests do not take extra locks.
type RecoveryStatusSource interface {
	RecoveryStatus(key state.RouteEntryKey, now time.Time) state.RecoveryStatus
}

func EffectiveEntryWeight(configured int, phase state.RecoveryPhase) int {
	if phase == state.RecoveryPhaseNormal {
		return configured
	}
	return state.EffectiveRecoveryWeight(configured, phase)
}

func EffectiveConcurrencyLimit(configured int, phase state.RecoveryPhase) int {
	if phase == state.RecoveryPhaseHalfOpen {
		return 1
	}
	if phase == state.RecoveryPhaseNormal || configured <= 0 {
		return configured
	}
	fraction := state.EffectiveRecoveryWeight(100, phase)
	if fraction < 1 {
		fraction = 1
	}
	limit := configured * fraction / 100
	if limit < 1 {
		return 1
	}
	return limit
}

func NewWithRecoveryStatus(
	snapshot *state.ConfigSnapshot,
	credentials CredentialSource,
	query Query,
	random *rand.Rand,
	now time.Time,
	statuses map[state.RouteEntryKey]state.RecoveryStatus,
) *Iterator {
	iterator := newWithClock(snapshot, credentials, query, random, func() time.Time { return now })
	// Keep the normal construction path unchanged; recovery is an opt-in
	// overlay used only by callers that own recovery state.
	for i := range iterator.regular.tierTargetsByMode {
		for tier, targets := range iterator.regular.tierTargetsByMode[i] {
			for j := range targets {
				if status, ok := statuses[state.RouteEntryKey{GroupID: targets[j].target.GroupID, EntryID: targets[j].target.EntryID}]; ok {
					targets[j].target.EntryWeight = EffectiveEntryWeight(targets[j].target.EntryWeight, status.Phase)
				}
			}
			iterator.regular.tierTargetsByMode[i][tier] = targets
		}
	}
	return iterator
}

// NewRecovering only touches targets eligible for this request.
func NewRecovering(snapshot *state.ConfigSnapshot, credentials CredentialSource, query Query, random *rand.Rand, source RecoveryStatusSource, now time.Time) *Iterator {
	it := New(snapshot, credentials, query, random)
	for _, pool := range []*candidatePool{&it.regular, &it.storeDowngraded} {
		for _, tiers := range pool.tierTargetsByMode {
			for _, targets := range tiers {
				for i := range targets {
					t := &targets[i].target
					status := source.RecoveryStatus(state.RouteEntryKey{GroupID: t.GroupID, EntryID: t.EntryID}, now)
					t.EntryWeight = EffectiveEntryWeight(t.EntryWeight, status.Phase)
				}
			}
		}
	}
	return it
}

// RecoveryStatusesForSnapshot snapshots only entries present in the current
// route catalog, avoiding a full runtime scan for ordinary requests.
func RecoveryStatusesForSnapshot(
	source RecoveryStatusSource,
	snapshot *state.ConfigSnapshot,
	now time.Time,
) map[state.RouteEntryKey]state.RecoveryStatus {
	result := make(map[state.RouteEntryKey]state.RecoveryStatus)
	if source == nil || snapshot == nil {
		return result
	}
	seen := make(map[state.RouteEntryKey]struct{})
	for _, byProtocol := range snapshot.ExecutionRouteCatalog {
		for _, byOperation := range byProtocol {
			for _, targets := range byOperation {
				for _, target := range targets {
					key := state.RouteEntryKey{GroupID: target.GroupID, EntryID: target.EntryID}
					if _, duplicate := seen[key]; duplicate {
						continue
					}
					seen[key] = struct{}{}
					status := source.RecoveryStatus(key, now)
					if status.Phase != state.RecoveryPhaseNormal {
						result[key] = status
					}
				}
			}
		}
	}
	return result
}
