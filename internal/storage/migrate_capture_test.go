package storage

import (
	"path/filepath"
	"testing"
	"time"

	migrationfiles "gpt-load/internal/storage/migrations"
	"gpt-load/internal/storage/models"
)

func TestMigrateCaptureDatabaseCopiesAndResumes(t *testing.T) {
	dir := t.TempDir()
	source, target := filepath.Join(dir, "main.db"), filepath.Join(dir, "capture.db")
	db, err := Open(source)
	if err != nil {
		t.Fatal(err)
	}
	if err := AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
	if err := migrationfiles.Up0012(db); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UnixMilli()
	for _, row := range []models.DebugCapture{{ID: "keep", State: "active", ExpiresAtMS: now + 3600000}, {ID: "expired", State: "completed", ExpiresAtMS: now - 1}} {
		if err := db.Create(&row).Error; err != nil {
			t.Fatal(err)
		}
	}
	if err := db.Create(&models.DebugCaptureAttempt{ID: "a", CaptureID: "keep", Sequence: 1, State: "active"}).Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&models.DebugCaptureChunk{CaptureID: "keep", AttemptID: "a", Part: "body", Direction: "request", Data: []byte{0, 1, 2}, Encoding: "identity"}).Error; err != nil {
		t.Fatal(err)
	}
	pool, _ := db.DB()
	if err := pool.Close(); err != nil {
		t.Fatal(err)
	}
	if err := MigrateCaptureDatabase(source, target); err != nil {
		t.Fatal(err)
	}
	if err := MigrateCaptureDatabase(source, target); err != nil {
		t.Fatal(err)
	}
	capture, err := OpenCaptureDatabase(target)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { p, _ := capture.DB(); _ = p.Close() }()
	var sessions []models.DebugCapture
	if err := capture.Find(&sessions).Error; err != nil {
		t.Fatal(err)
	}
	if len(sessions) != 1 || sessions[0].ID != "keep" || sessions[0].State != "failed" {
		t.Fatalf("sessions: %#v", sessions)
	}
	var chunks []models.DebugCaptureChunk
	if err := capture.Find(&chunks).Error; err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 1 || string(chunks[0].Data) != string([]byte{0, 1, 2}) {
		t.Fatalf("chunks: %#v", chunks)
	}
	mainDB, err := Open(source)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { p, _ := mainDB.DB(); _ = p.Close() }()
	if mainDB.Migrator().HasTable("debug_captures") {
		t.Fatal("source tables retained")
	}
	if err := AutoMigrate(mainDB); err != nil {
		t.Fatal(err)
	}
}
