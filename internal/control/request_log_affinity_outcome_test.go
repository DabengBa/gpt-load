package control

import (
	"encoding/json"
	"testing"
)

func TestRequestLogAffinityOutcomeFilterAndJSON(t *testing.T) {
	for _, value := range []string{"hit", "miss", "fallback", "none", "disabled", "unavailable"} {
		query, err := parseRequestLogQuery("affinity_outcome=" + value)
		if err != nil || query.AffinityOutcome != value {
			t.Fatalf("filter %s: %+v %v", value, query, err)
		}
	}
	if _, err := parseRequestLogQuery("affinity_outcome=invalid"); err == nil {
		t.Fatal("invalid outcome accepted")
	}
	data, err := json.Marshal(requestLogItemResponse{AffinityOutcome: "fallback", AffinityFallbackReason: "capacity", RetryStopReason: "retry_budget_exhausted", DispatchReasonSummary: `{"static":"no_route_target"}`})
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(data, &fields); err != nil {
		t.Fatal(err)
	}
	for key, value := range map[string]string{"affinity_outcome": "fallback", "affinity_fallback_reason": "capacity", "retry_stop_reason": "retry_budget_exhausted", "dispatch_reason_summary": `{"static":"no_route_target"}`} {
		if fields[key] != value {
			t.Fatalf("%s = %v, want %s", key, fields[key], value)
		}
	}
}
