package storage

import (
	"gpt-load/internal/storage/models"
	"testing"
)

func TestFreshStreamTotalSetting(t *testing.T) {
	db := openInternalMigrationTestDatabase(t)
	if err := AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
	var row models.SystemSetting
	if err := db.Where("key = ?", "stream_total_timeout").Take(&row).Error; err != nil {
		t.Fatal(err)
	}
	if row.Value != "0" {
		t.Fatalf("value = %q", row.Value)
	}
	if err := db.Delete(&row).Error; err != nil {
		t.Fatal(err)
	}
	if err := AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
	var count int64
	if err := db.Model(&models.SystemSetting{}).Where("key = ?", "stream_total_timeout").Count(&count).Error; err != nil || count != 0 {
		t.Fatalf("reset must persist: count=%d err=%v", count, err)
	}
}

func TestUpgradeDoesNotSeedStreamTotal(t *testing.T) {
	db := openInternalMigrationTestDatabase(t)
	if err := applyMigrationRegistry(db, migrations[:len(migrations)-1]); err != nil {
		t.Fatal(err)
	}
	if err := db.Exec("DELETE FROM system_settings WHERE key = ?", "stream_total_timeout").Error; err != nil {
		t.Fatal(err)
	}
	if err := AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
	var count int64
	if err := db.Model(&models.SystemSetting{}).Where("key = ?", "stream_total_timeout").Count(&count).Error; err != nil || count != 0 {
		t.Fatalf("upgrade count=%d err=%v", count, err)
	}
}
