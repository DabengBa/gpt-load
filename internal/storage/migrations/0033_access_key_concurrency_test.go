package migrations_test

import (
	"gpt-load/internal/storage/migrations"
	"testing"
)

func TestAccessKeyConcurrencyMigrationPreservesLegacyRows(t *testing.T) {
	db := openInitialTestDatabase(t)
	if err := migrations.Up0001(db); err != nil {
		t.Fatal(err)
	}
	if err := db.Exec(`INSERT INTO access_keys (name,key_value,key_hash,key_suffix,status,filters,rpm_limit,created_at_ms,updated_at_ms) VALUES ('legacy','cipher','hash','1234','active','{}',0,0,0)`).Error; err != nil {
		t.Fatal(err)
	}
	if err := migrations.Up0033(db); err != nil {
		t.Fatal(err)
	}
	var value int
	if err := db.Table("access_keys").Select("concurrency_limit").Where("name = ?", "legacy").Scan(&value).Error; err != nil {
		t.Fatal(err)
	}
	if value != 0 {
		t.Fatalf("legacy limit = %d, want 0", value)
	}
	if err := migrations.Up0033(db); err != nil {
		t.Fatal(err)
	}
}
