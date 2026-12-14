package migrations_test

import (
	"testing"

	"gpt-load/internal/storage/migrations"
)

func TestAffinityOutcomeMigrationPreservesHistoricalUnknown(t *testing.T) {
	db := openInitialTestDatabase(t)
	if err := db.Exec("CREATE TABLE request_logs (id TEXT PRIMARY KEY)").Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Exec("INSERT INTO request_logs (id) VALUES ('historical')").Error; err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := migrations.Up0033(db); err != nil {
			t.Fatal(err)
		}
	}
	var row struct{ AffinityOutcome, AffinityFallbackReason, RetryStopReason string }
	if err := db.Table("request_logs").Take(&row).Error; err != nil {
		t.Fatal(err)
	}
	if row.AffinityOutcome != "" || row.AffinityFallbackReason != "" || row.RetryStopReason != "" {
		t.Fatalf("historical values: %+v", row)
	}
}
