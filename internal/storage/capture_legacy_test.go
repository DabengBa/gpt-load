package storage

import (
	"path/filepath"
	"testing"

	migrationfiles "gpt-load/internal/storage/migrations"
	"gpt-load/internal/storage/models"
)

func TestMainRejectsUnsplitCaptureData(t *testing.T) {
	db, err := Open(filepath.Join(t.TempDir(), "main.db"))
	if err != nil {
		t.Fatal(err)
	}
	pool, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := pool.Close(); err != nil {
			t.Errorf("closing pool: %v", err)
		}
	}()
	if err := AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
	if err := migrationfiles.Up0012(db); err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&models.DebugCapture{ID: "retained", State: "completed"}).Error; err != nil {
		t.Fatal(err)
	}
	if err := AutoMigrate(db); err == nil {
		t.Fatal("expected rejection of unsplit data")
	}
	var count int64
	if err := db.Model(&models.DebugCapture{}).Count(&count).Error; err != nil || count != 1 {
		t.Fatalf("capture count=%d error=%v", count, err)
	}
}
