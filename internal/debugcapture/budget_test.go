package debugcapture

import (
	"testing"
)

func TestRuntimeBudgetHealthExposesDropReasons(t *testing.T) {
	runtime := NewRuntime(true, nil)
	runtime.RecordDroppedSession()
	runtime.RecordDroppedAttempt()
	runtime.RecordDroppedBudget()
	runtime.RecordDroppedQueueFull()
	runtime.RecordDroppedBodyLimit()
	health, err := runtime.Health()
	if err != nil {
		t.Fatal(err)
	}
	if health.DroppedSessionsTotal != 1 || health.DroppedAttemptsTotal != 1 ||
		health.DroppedBudgetTotal != 1 || health.DroppedQueueFullTotal != 1 || health.DroppedBodyLimitTotal != 1 {
		t.Fatalf("drop health = %#v", health)
	}
}
