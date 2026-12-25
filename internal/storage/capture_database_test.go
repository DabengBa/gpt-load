package storage

import (
	"path/filepath"
	"testing"
)

func TestCaptureDatabaseIsolation(t *testing.T) {
	db, err := OpenCaptureDatabase(filepath.Join(t.TempDir(), "capture.db"))
	if err != nil {
		t.Fatal(err)
	}
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := sqlDB.Close(); err != nil {
			t.Errorf("closing sqlDB: %v", err)
		}
	}()
	if !db.Migrator().HasTable("debug_capture_chunks") {
		t.Fatal("capture schema missing")
	}
	var mode int
	if err := db.Raw("PRAGMA auto_vacuum").Scan(&mode).Error; err != nil || mode != 2 {
		t.Fatalf("auto_vacuum=%d err=%v", mode, err)
	}
}

func TestMainDatabaseHasNoCaptureTables(t *testing.T) {
	db, err := Open(filepath.Join(t.TempDir(), "main.db"))
	if err != nil {
		t.Fatal(err)
	}
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := sqlDB.Close(); err != nil {
			t.Errorf("closing sqlDB: %v", err)
		}
	}()
	if err := AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
	if db.Migrator().HasTable("debug_captures") {
		t.Fatal("main database contains capture table")
	}
	if err := AutoMigrate(db); err != nil {
		t.Fatal(err)
	}
}
