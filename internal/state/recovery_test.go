package state

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func recoveryFixture(now time.Time) (*Manager, *ConfigSnapshot, RouteEntryKey, CredentialRuntimeView, EntryRuntimeView) {
	return recoveryFixtureWithLimit(1, now)
}

func recoveryFixtureWithLimit(limit int, now time.Time) (*Manager, *ConfigSnapshot, RouteEntryKey, CredentialRuntimeView, EntryRuntimeView) {
	snapshot := capacitySnapshot(limit)
	snapshot.Settings.RecoveryDurationSeconds = 60
	key := RouteEntryKey{GroupID: 1, EntryID: "e1"}
	credential := CredentialRuntimeView{
		ID: 1, GroupID: 1, IdentityGeneration: 7,
		FailureCount: 1, CooldownUntil: now.Add(-time.Second),
	}
	entry := EntryRuntimeView{
		Key: key, FailureCount: 1, CooldownUntil: now.Add(-time.Second),
	}
	manager := NewManager()
	manager.publishCompiled(snapshot, nil)
	return manager, snapshot, key, credential, entry
}

func TestRecoveryCapacityHalfOpenAllowsOneProbe(t *testing.T) {
	now := time.Unix(1700000000, 0)
	manager, snapshot, key, credential, entry := recoveryFixture(now)
	first, result := manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now)
	if result != CapacityAdmitted {
		t.Fatalf("first admission = %v, want %v", result, CapacityAdmitted)
	}
	if _, result = manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now); result != CapacityRecoveryFull {
		t.Fatalf("second admission = %v, want %v", result, CapacityRecoveryFull)
	}
	if _, result = manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, true, now); result != CapacityRecoveryFull {
		t.Fatalf("affinity admission = %v, want %v", result, CapacityRecoveryFull)
	}
	first.Release()
	if _, result = manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now); result != CapacityAdmitted {
		t.Fatalf("admission after release = %v, want %v", result, CapacityAdmitted)
	}
}

func TestRecoverySettlementRejectsStaleCycleBeforeApply(t *testing.T) {
	now := time.Unix(1700000000, 0)
	manager, snapshot, key, credential, entry := recoveryFixture(now)
	reservation, result := manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now)
	if result != CapacityAdmitted {
		t.Fatalf("admission = %v", result)
	}
	called := false
	if reservation.SettleRecovery(RecoverySettlement{
		Outcome: RecoveryOutcomeReisolate,
		Cycle:   reservation.RecoveryCycle() + 1,
		Now:     now,
		Apply: func(RecoverySettlement) bool {
			called = true
			return true
		},
	}) {
		t.Fatal("stale settlement accepted")
	}
	if called {
		t.Fatal("stale settlement applied health effect")
	}
	reservation.Release()
}

func TestRecoverySettlementSuccessAdvancesPhase(t *testing.T) {
	now := time.Unix(1700000000, 0)
	manager, snapshot, key, credential, entry := recoveryFixtureWithLimit(0, now)
	probe, result := manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now)
	if result != CapacityAdmitted {
		t.Fatalf("probe admission = %v", result)
	}
	if !probe.SettleRecovery(RecoverySettlement{
		Outcome: RecoveryOutcomeSuccess,
		Cycle:   probe.RecoveryCycle(),
		Now:     now,
	}) {
		t.Fatal("probe settlement rejected")
	}
	probe.Release()

	status := manager.RecoveryStatus(key, now)
	if status.Phase != RecoveryPhaseEarly || status.HardSlot != 2 {
		t.Fatalf("status = %+v, want early phase with 2 slots", status)
	}
	first, result := manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now)
	if result != CapacityAdmitted {
		t.Fatalf("early admission = %v", result)
	}
	second, result := manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now)
	if result != CapacityAdmitted {
		t.Fatalf("second early admission = %v", result)
	}
	if _, result = manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now); result != CapacityRecoveryFull {
		t.Fatalf("third early admission = %v, want %v", result, CapacityRecoveryFull)
	}
	first.Release()
	second.Release()
	if _, result = manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now); result != CapacityAdmitted {
		t.Fatalf("admission after early phase settlement = %v", result)
	}
}

func TestRecoveryCapacityConcurrentHalfOpen(t *testing.T) {
	now := time.Unix(1700000000, 0)
	manager, snapshot, key, credential, entry := recoveryFixture(now)
	var admitted atomic.Int32
	var inFlight atomic.Int32
	var maxInFlight atomic.Int32
	var wg sync.WaitGroup
	start := make(chan struct{})
	for range 100 {
		wg.Go(func() {
			<-start
			reservation, result := manager.AcquireCapacityForRecovery(snapshot, key, credential, entry, false, now)
			if result == CapacityAdmitted {
				admitted.Add(1)
				current := inFlight.Add(1)
				for {
					peak := maxInFlight.Load()
					if current <= peak || maxInFlight.CompareAndSwap(peak, current) {
						break
					}
				}
				inFlight.Add(-1)
				reservation.Release()
			}
		})
	}
	close(start)
	wg.Wait()
	if maxInFlight.Load() != 1 {
		t.Fatalf("max in-flight = %d, want 1 (admitted %d)", maxInFlight.Load(), admitted.Load())
	}
}

func TestRecoveryWeightScalingKeepsSmallPositiveWeight(t *testing.T) {
	if got := EffectiveRecoveryWeight(1, RecoveryPhaseEarly); got != 1 {
		t.Fatalf("early weight = %d, want 1", got)
	}
	if got := EffectiveRecoveryWeight(100, RecoveryPhaseMiddle); got != 25 {
		t.Fatalf("middle weight = %d, want 25", got)
	}
	if got := EffectiveRecoveryWeight(100, RecoveryPhaseLate); got != 50 {
		t.Fatalf("late weight = %d, want 50", got)
	}
	if got := EffectiveRecoveryWeight(100, RecoveryPhaseNormal); got != 100 {
		t.Fatalf("normal weight = %d, want 100", got)
	}
	if got := EffectiveRecoveryWeight(0, RecoveryPhaseEarly); got != 0 {
		t.Fatalf("zero weight = %d, want 0", got)
	}
}

func TestCredentialProbeSharedAcrossEntriesAndProgress(t *testing.T) {
	now := time.Unix(12345, 0)
	m, s, k, c, _ := recoveryFixtureWithLimit(0, now)
	c.FailureCount = 0
	other := RouteEntryKey{GroupID: k.GroupID, EntryID: "other"}
	m.capacity[other] = &entryCapacity{key: other, present: true, active: true}
	acquire := func(key RouteEntryKey) *CapacityReservation {
		r, _ := m.AcquireCapacityForRecovery(s, key, c, EntryRuntimeView{Key: key}, true, now)
		return r
	}
	r := acquire(k)
	if r == nil || r.RecoveryCycle() == 0 || acquire(other) != nil {
		t.Fatal("expected shared single probe")
	}
	for i, phase := range []RecoveryPhase{RecoveryPhaseEarly, RecoveryPhaseMiddle, RecoveryPhaseLate, RecoveryPhaseNormal} {
		if !r.SettleRecovery(RecoverySettlement{Outcome: RecoveryOutcomeSuccess, Cycle: r.RecoveryCycle(), Now: now}) {
			t.Fatal("failed settlement", i)
		}
		r.Release()
		if got := m.RecoveryStatus(other, now).Phase; got != phase {
			t.Fatalf("got %d want %d", got, phase)
		}
		c.CooldownUntil = time.Time{}
		now = now.Add(time.Minute)
		r = acquire(other)
		if r == nil {
			t.Fatal("missing slot")
		}
	}
	r.Release()
}
