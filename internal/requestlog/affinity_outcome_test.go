package requestlog

import (
	"gpt-load/internal/platform/redact"

	"reflect"
	"testing"
)

func TestAffinityOutcomePersistenceAndFilter(t *testing.T) {
	db, _ := openRequestLogFileDB(t)
	event := testEvent("00000000-0000-4000-8000-000000000001")
	values := map[string]string{"AffinityOutcome": "fallback", "AffinityFallbackReason": "capacity", "RetryStopReason": "retry_budget_exhausted"}

	for name, value := range values {
		field := reflect.ValueOf(&event).Elem().FieldByName(name)
		if !field.IsValid() {
			t.Fatalf("telemetry missing %s", name)
		}

		field.SetString(value)
	}
	row, err := mapEvent(redact.New(), event)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&row).Error; err != nil {
		t.Fatal(err)
	}
	query := ListQuery{}
	field := reflect.ValueOf(&query).Elem().FieldByName("AffinityOutcome")
	if !field.IsValid() {
		t.Fatal("missing affinity outcome filter")
	}
	field.SetString("fallback")
	page, err := newRequestLogTestService(db).List(t.Context(), query)
	if err != nil || len(page.Items) != 1 {
		t.Fatalf("list: %+v, %v", page, err)
	}
	for name, want := range values {
		field := reflect.ValueOf(page.Items[0]).FieldByName(name)
		if !field.IsValid() || field.String() != want {
			t.Fatalf("%s = %v, want %s", name, field, want)
		}
	}
	field.SetString("hit")
	page, err = newRequestLogTestService(db).List(t.Context(), query)
	if err != nil || len(page.Items) != 0 {
		t.Fatalf("nonmatching filter: %+v, %v", page, err)
	}
}
