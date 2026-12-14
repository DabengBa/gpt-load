package storage

import (
	"os"
	"path/filepath"
	"testing"

	migrationfiles "gpt-load/internal/storage/migrations"
	"gpt-load/internal/storage/models"
)

func TestCaptureMigrationRefusesUnrelatedTargetWithoutChangingIt(t *testing.T) {
	dir := t.TempDir()
	sourcePath := filepath.Join(dir, "source.db")
	targetPath := filepath.Join(dir, "target.db")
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
	if err := source.Create(&models.DebugCapture{ID: "legacy", State: "completed", ExpiresAtMS: 9223372036854775807}).Error; err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(targetPath, []byte("unrelated"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := MigrateCaptureDatabase(sourcePath, targetPath); err == nil {
		t.Fatal("accepted unrelated target")
	}
	data, err := os.ReadFile(targetPath)
	if err != nil || string(data) != "unrelated" {
		t.Fatalf("target changed: %q %v", data, err)
	}
	if !source.Migrator().HasTable("debug_captures") {
		t.Fatal("source removed")
	}
	if err := MigrateCaptureDatabase(sourcePath, sourcePath); err == nil {
		t.Fatal("accepted same database")
	}
}
