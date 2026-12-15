package storage

import (
	"path/filepath"
	"testing"
	"time"

	migrationfiles "gpt-load/internal/storage/migrations"
	"gpt-load/internal/storage/models"
)

func TestMigrateCaptureDatabaseCopiesAllPages(t *testing.T) {
	dir := t.TempDir()
	sourcePath, targetPath := filepath.Join(dir, "main.db"), filepath.Join(dir, "capture.db")
	source, err := Open(sourcePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := AutoMigrate(source); err != nil {
		t.Fatal(err)
	}
	if err := migrationfiles.Up0012(source); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UnixMilli()
	if err := source.Create(&models.DebugCapture{ID: "keep", State: "completed", ExpiresAtMS: now + 3600000}).Error; err != nil {
		t.Fatal(err)
	}
	if err := source.Create(&models.DebugCaptureAttempt{ID: "a", CaptureID: "keep", Sequence: 1, State: "completed"}).Error; err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 300; i++ {
		if err := source.Create(&models.DebugCaptureChunk{
			CaptureID: "keep", AttemptID: "a", Part: "body", Direction: "request", Encoding: "identity", Data: []byte{byte(i)},
		}).Error; err != nil {
			t.Fatal(err)
		}
	}
	pool, _ := source.DB()
	if err := pool.Close(); err != nil {
		t.Fatal(err)
	}
	if err := MigrateCaptureDatabase(sourcePath, targetPath); err != nil {
		t.Fatal(err)
	}
	target, err := OpenCaptureDatabase(targetPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { p, _ := target.DB(); _ = p.Close() }()
	var count int64
	if err := target.Model(&models.DebugCaptureChunk{}).Where("capture_id = ?", "keep").Count(&count).Error; err != nil {
		t.Fatal(err)
	}
	if count != 300 {
		t.Fatalf("chunk count = %d, want 300", count)
	}
}
