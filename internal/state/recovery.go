package state

import (
	"strings"
	"time"
)

const (
	recoveryPhaseFirstFraction  = 10
	recoveryPhaseSecondFraction = 25
	recoveryPhaseLateFraction   = 50
	recoveryPhaseFullFraction   = 100
)

// RecoveryPhase is one point of the controlled-recovery state machine. A
// half-open target accepts one probe; later phases only open after successful
// feedback, so idle time alone never restores full traffic.
type RecoveryPhase uint8

const (
	RecoveryPhaseHalfOpen RecoveryPhase = iota
	RecoveryPhaseEarly
	RecoveryPhaseMiddle
	RecoveryPhaseLate
	RecoveryPhaseNormal
)

type RecoveryOutcome string

const (
	RecoveryOutcomeSuccess       RecoveryOutcome = "success"
	RecoveryOutcomeReisolate     RecoveryOutcome = "reisolate"
	RecoveryOutcomeNeutral       RecoveryOutcome = "neutral"
	RecoveryOutcomeConfiguration RecoveryOutcome = "configuration"
)

// RecoverySettlement is the atomic health handoff for one reservation. Apply
// runs only after the cycle and identity checks pass; it must be a short
// registry/stats mutation under the manager's publication lock.
type RecoverySettlement struct {
	Outcome              RecoveryOutcome
	Cycle                uint64
	CredentialID         uint
	CredentialGroupID    uint
	CredentialGeneration uint64
	EntryKey             RouteEntryKey
	EntryFailureVersion  uint64
	Now                  time.Time
	Apply                func(RecoverySettlement) bool
}

type recoveryState struct {
	cycle           uint64
	phase           RecoveryPhase
	probeSuccessAt  time.Time
	deadline        time.Time
	key             RouteEntryKey
	credentialID    uint
	credentialGroup uint
	credentialEpoch uint64
	entryFailureVer uint64
	inUse           int
}

func EffectiveRecoveryWeight(configured int, phase RecoveryPhase) int {
	if configured <= 0 {
		return 0
	}
	fraction := recoveryPhaseFraction(phase)
	if fraction >= recoveryPhaseFullFraction {
		return configured
	}
	scaled := configured * fraction / recoveryPhaseFullFraction
	// Keep a positive configured weight schedulable without inflating an
	// already meaningful weight by a full percentage point.
	if scaled == 0 {
		return 1
	}
	return scaled
}

func RecoveryHardSlot(phase RecoveryPhase) int {
	switch phase {
	case RecoveryPhaseHalfOpen:
		return 1
	case RecoveryPhaseEarly:
		return 2
	case RecoveryPhaseMiddle:
		return 4
	case RecoveryPhaseLate:
		return 8
	default:
		return 0
	}
}

func recoveryPhaseFraction(phase RecoveryPhase) int {
	switch phase {
	case RecoveryPhaseHalfOpen:
		return 1
	case RecoveryPhaseEarly:
		return recoveryPhaseFirstFraction
	case RecoveryPhaseMiddle:
		return recoveryPhaseSecondFraction
	case RecoveryPhaseLate:
		return recoveryPhaseLateFraction
	default:
		return recoveryPhaseFullFraction
	}
}

func (m *Manager) RecoveryStatus(key RouteEntryKey, now time.Time) RecoveryStatus {
	m.publishMu.RLock()
	defer m.publishMu.RUnlock()
	status := RecoveryStatus{Phase: RecoveryPhaseNormal}
	for _, k := range []RouteEntryKey{{GroupID: key.GroupID}, key} {
		s := m.recovery[k]
		if s == nil || s.phase >= status.Phase {
			continue
		}
		status = RecoveryStatus{Cycle: s.cycle, Phase: s.phase, HardSlot: RecoveryHardSlot(s.phase), WeightFraction: recoveryPhaseFraction(s.phase), CurrentOccupancy: s.inUse, CredentialID: s.credentialID, CredentialGroupID: s.credentialGroup, CredentialGeneration: s.credentialEpoch, EntryFailureVersion: s.entryFailureVer}
	}
	return status
}

type RecoveryStatus struct {
	Cycle                uint64
	Phase                RecoveryPhase
	HardSlot             int
	WeightFraction       int
	CurrentOccupancy     int
	CredentialID         uint
	CredentialGroupID    uint
	CredentialGeneration uint64
	EntryFailureVersion  uint64
}

func (m *Manager) AcquireCapacityForRecovery(snapshot *ConfigSnapshot, key RouteEntryKey, c CredentialRuntimeView, entry EntryRuntimeView, affinity bool, now time.Time) (*CapacityReservation, CapacityAdmission) {
	key.EntryID = strings.TrimSpace(key.EntryID)
	m.publishMu.Lock()
	defer m.publishMu.Unlock()
	cap := m.capacity[key]
	if cap == nil || !cap.present || !cap.active {
		if m.current.Load() != snapshot {
			return nil, CapacitySnapshotChanged
		}
		return nil, CapacityUnavailable
	}
	if c.Blacklisted || entry.Blacklisted || c.CooldownUntil.After(now) || entry.CooldownUntil.After(now) {
		return nil, CapacityUnavailable
	}
	r := &CapacityReservation{manager: m, entry: cap, recoveryKey: key, recoveryCredential: c.ID, recoveryGeneration: c.IdentityGeneration, recoveryEntryVer: entry.FailureVersion}
	// Each group has one active credential. The empty entry key owns its shared slot.
	for i, k := range []RouteEntryKey{{GroupID: key.GroupID}, key} {
		deadline := c.CooldownUntil
		if c.RecoveryAfter.After(deadline) {
			deadline = c.RecoveryAfter
		}
		if i == 1 {
			deadline = entry.CooldownUntil
			if entry.RecoveryAfter.After(deadline) {
				deadline = entry.RecoveryAfter
			}
		}
		s := m.recovery[k]
		if s != nil && (s.credentialID != c.ID || s.credentialEpoch != c.IdentityGeneration) {
			delete(m.recovery, k)
			s = nil
		}
		if !deadline.IsZero() && (s == nil || !deadline.Equal(s.deadline)) {
			if m.recovery == nil {
				m.recovery = make(map[RouteEntryKey]*recoveryState)
			}
			m.nextCycle++
			s = &recoveryState{key: k, cycle: m.nextCycle, credentialID: c.ID, credentialGroup: key.GroupID, credentialEpoch: c.IdentityGeneration, entryFailureVer: entry.FailureVersion, deadline: deadline}
			m.recovery[k] = s
		}
		if s == nil || s.phase == RecoveryPhaseNormal {
			continue
		}
		limit := RecoveryHardSlot(s.phase)
		if cap.limit > 0 && s.phase != RecoveryPhaseHalfOpen {
			limit = EffectiveRecoveryWeight(cap.limit, s.phase)
		}
		if s.inUse >= limit {
			return nil, CapacityRecoveryFull
		}
		r.recoverySlots[i] = s
		r.recoveryCycle = s.cycle
	}
	if !affinity && cap.limit > 0 && cap.inUse >= cap.limit {
		return nil, CapacityFull
	}
	for _, s := range r.recoverySlots {
		if s != nil {
			s.inUse++
		}
	}
	cap.inUse++
	return r, CapacityAdmitted
}

func (r *CapacityReservation) SettleRecovery(a RecoverySettlement) bool {
	if r == nil || r.manager == nil {
		return false
	}
	m := r.manager
	m.publishMu.Lock()
	defer m.publishMu.Unlock()
	if r.recoveryCycle == 0 || a.Cycle != r.recoveryCycle || a.CredentialID != 0 && a.CredentialID != r.recoveryCredential || a.CredentialGeneration != 0 && a.CredentialGeneration != r.recoveryGeneration || a.EntryKey.EntryID != "" && a.EntryKey != r.recoveryKey {
		return false
	}
	for _, s := range r.recoverySlots {
		if s != nil && m.recovery[s.key] != s {
			return false
		}
	}
	if a.Apply != nil && !a.Apply(a) {
		return false
	}
	duration := time.Duration(m.Current().Settings.RecoveryDurationSeconds) * time.Second
	for _, s := range r.recoverySlots {
		if s == nil {
			continue
		}
		switch a.Outcome {
		case RecoveryOutcomeReisolate, RecoveryOutcomeConfiguration:
			delete(m.recovery, s.key)
		case RecoveryOutcomeSuccess:
			elapsed := a.Now.Sub(s.probeSuccessAt)
			switch s.phase {
			case RecoveryPhaseHalfOpen:
				s.phase = RecoveryPhaseEarly
				s.probeSuccessAt = a.Now
			case RecoveryPhaseEarly:
				if elapsed >= duration/4 {
					s.phase = RecoveryPhaseMiddle
				}
			case RecoveryPhaseMiddle:
				if elapsed >= duration/2 {
					s.phase = RecoveryPhaseLate
				}
			case RecoveryPhaseLate:
				if elapsed >= duration {
					s.phase = RecoveryPhaseNormal
				}
			}
		}
	}
	return true
}
func (r *CapacityReservation) releaseRecoveryLocked() {
	for _, s := range r.recoverySlots {
		if s != nil {
			s.inUse--
		}
	}
	r.recoveryCycle = 0
}
func (r *CapacityReservation) RecoveryCycle() uint64 {
	if r == nil {
		return 0
	}
	return r.recoveryCycle
}
