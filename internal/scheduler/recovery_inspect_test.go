package scheduler

import (
	"gpt-load/internal/state"
	"testing"
)

func TestInspectWithoutRecoveryUsesNormalWeight(t *testing.T) {
	result, err := InspectWithRecovery(singleInspectSnapshot(t), []CredentialRuntimeView{{ID: 11, GroupID: 1}}, nil, nil, inspectQuery(), inspectNow())
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Groups) == 0 {
		t.Fatal("no inspected entries")
	}
	for _, group := range result.Groups {
		if group.RecoveryPhase != state.RecoveryPhaseNormal || group.EffectiveWeight != group.EntryWeight {
			t.Fatalf("normal entry reports recovery: %+v", group)
		}
	}
}
