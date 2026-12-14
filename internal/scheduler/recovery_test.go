package scheduler

import (
	"math/rand"
	"testing"
	"time"

	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

func TestEffectiveRecoveryWeightMatchesStateScaling(t *testing.T) {
	if got := EffectiveEntryWeight(100, state.RecoveryPhaseMiddle); got != state.EffectiveRecoveryWeight(100, state.RecoveryPhaseMiddle) {
		t.Fatalf("scheduler middle weight = %d", got)
	}

	if got := EffectiveEntryWeight(1, state.RecoveryPhaseEarly); got != 1 {
		t.Fatalf("small positive weight = %d, want 1", got)
	}

	if got := EffectiveEntryWeight(0, state.RecoveryPhaseLate); got != 0 {
		t.Fatalf("zero weight = %d, want 0", got)
	}
}

func TestEffectiveConcurrencyLimitHonorsRecoveryCoefficient(t *testing.T) {
	if got := EffectiveConcurrencyLimit(8, state.RecoveryPhaseMiddle); got != 2 {
		t.Fatalf("middle limit = %d, want 2", got)
	}
	if got := EffectiveConcurrencyLimit(0, state.RecoveryPhaseEarly); got != 0 {
		t.Fatalf("unlimited limit = %d, want 0", got)
	}
	if got := EffectiveConcurrencyLimit(1, state.RecoveryPhaseEarly); got != 1 {
		t.Fatalf("low configured limit = %d, want 1", got)
	}
}

func TestIteratorUsesEffectiveRecoveryWeight(t *testing.T) {
	now := time.Unix(1700000000, 0)
	status := map[state.RouteEntryKey]state.RecoveryStatus{
		{GroupID: 1, EntryID: "derived:gpt-4o#gpt-4o"}: {Phase: state.RecoveryPhaseMiddle, HardSlot: 4, WeightFraction: 25},
		{GroupID: 2, EntryID: "derived:gpt-4o#gpt-4o"}: {Phase: state.RecoveryPhaseHalfOpen, HardSlot: 1, WeightFraction: 1},
	}
	iterator := NewWithRecoveryStatus(
		schedulerSnapshot(t),
		fakeCredentialSource{keys: []state.CredentialMeta{{ID: 11, GroupID: 1}}},
		Query{ClientProtocol: protocol.OpenAICompletions, Operation: execution.OperationChatCompletion, ExternalModel: modelPointer("gpt-4o")},
		rand.New(zeroRandSource{}),
		now,
		status,
	)
	selection, err := iterator.Next()
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	if selection.CredentialID != 11 || selection.EntryID != "derived:gpt-4o#gpt-4o" {
		t.Fatalf("selection = %+v", selection)
	}
}
