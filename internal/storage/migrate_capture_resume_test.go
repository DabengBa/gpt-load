package storage

import (
	"path/filepath"
	"testing"
	"time"

	migrationfiles "gpt-load/internal/storage/migrations"
	"gpt-load/internal/storage/models"
)

func TestCaptureMigrationResumesPublishedTargetAndRejectsMismatch(t *testing.T) {
	dir := t.TempDir()
	sourcePath := filepath.Join(dir, "main.db")
	targetPath := filepath.Join(dir, "capture.db")
	source, err := Open(sourcePath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { p, _ := source.DB(); _ = p.Close() }()
	if err := AutoMigrate(source); err != nil {
		t.Fatal(err)
	}
	if err := migrationfiles.Up0012(source); err != nil {
		t.Fatal(err)
	}
	cutoff := time.Now().UnixMilli()
	if err := source.Create(&models.DebugCapture{ID: "old", State: "completed", ExpiresAtMS: cutoff + 60000}).Error; err != nil {
		t.Fatal(err)
	}
	target, err := OpenCaptureDatabase(targetPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := target.Exec("CREATE TABLE capture_migration (source TEXT NOT NULL, cutoff INTEGER NOT NULL)").Error; err != nil {
		t.Fatal(err)
	}
	if err := target.Exec("INSERT INTO capture_migration VALUES (?,?)", sourcePath, cutoff).Error; err != nil {
		t.Fatal(err)
	}
	if err := copyCaptureRows(source, target, cutoff, false); err != nil {
		t.Fatal(err)
	}
	if err := target.Create(&models.DebugCapture{ID: "new", State: "completed", ExpiresAtMS: cutoff + 60000}).Error; err != nil {
		t.Fatal(err)
	}
	if err := target.Create(&models.DebugCaptureAttempt{ID: "new-attempt", CaptureID: "new", Sequence: 1, State: "completed"}).Error; err != nil {
		t.Fatal(err)
	}
	if err := target.Create(&models.DebugCaptureChunk{CaptureID: "new", AttemptID: "new-attempt", Part: "body", Direction: "request", Encoding: "identity", Data: []byte("new")}).Error; err != nil {
		t.Fatal(err)
	}
	if err := target.Exec("UPDATE debug_captures SET error='changed' WHERE id='old'").Error; err != nil {
		t.Fatal(err)
	}
	pool, _ := target.DB()
	_ = pool.Close()
	if err := MigrateCaptureDatabase(sourcePath, targetPath); err == nil {
		t.Fatal("expected mismatch rejection")
	}
	if !source.Migrator().HasTable("debug_captures") {
		t.Fatal("mismatch deleted source")
	}
	target, err = OpenCaptureDatabase(targetPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := target.Exec("UPDATE debug_captures SET error='' WHERE id='old'").Error; err != nil {
		t.Fatal(err)
	}
	pool, _ = target.DB()
	_ = pool.Close()
	if err := MigrateCaptureDatabase(sourcePath, targetPath); err != nil {
		t.Fatal(err)
	}
	target, err = OpenCaptureDatabase(targetPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { p, _ := target.DB(); _ = p.Close() }()
	var count int64
	if err := target.Model(&models.DebugCapture{}).Count(&count).Error; err != nil || count != 2 {
		t.Fatalf("count=%d err=%v", count, err)
	}
}
