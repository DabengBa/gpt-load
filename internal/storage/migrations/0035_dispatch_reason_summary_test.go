package migrations_test

import (
	"testing"

	"gpt-load/internal/storage/migrations"
)

func TestDispatchReasonSummaryMigrationIsIdempotentAndDefaultsEmpty(t *testing.T) {
	db := openInitialTestDatabase(t)
	if err := db.Exec("CREATE TABLE request_logs (id TEXT PRIMARY KEY)").Error; err != nil {
		t.Fatal(err)
	}
	if err := migrations.Validate0035(db); err == nil {
		t.Fatal("Validate0035() expected error when column is missing")
	}
	if err := db.Exec("INSERT INTO request_logs (id) VALUES ('historical')").Error; err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := migrations.Up0035(db); err != nil {
			t.Fatal(err)
		}
	}
	var row struct{ DispatchReasonSummary string }
	if err := db.Table("request_logs").Take(&row).Error; err != nil {
		t.Fatal(err)
	}
	if row.DispatchReasonSummary != "" {
		t.Fatalf("historical dispatch_reason_summary = %q, want empty", row.DispatchReasonSummary)
	}
}
