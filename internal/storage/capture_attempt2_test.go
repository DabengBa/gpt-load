package storage

import (
	"net/url"
	"os"
	"path/filepath"
	"testing"
	"time"

	migrationfiles "gpt-load/internal/storage/migrations"
	"gpt-load/internal/storage/models"
)

func TestCaptureResumeRejectsExtraChildren(t *testing.T) {
	for _, extra := range []string{"attempt", "chunk"} {
		t.Run(extra, func(t *testing.T) {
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
			if err := source.Create(&models.DebugCaptureAttempt{ID: "a", CaptureID: "old", Sequence: 1, State: "completed"}).Error; err != nil {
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
			if extra == "attempt" {
				err = target.Create(&models.DebugCaptureAttempt{ID: "extra", CaptureID: "old", Sequence: 2, State: "completed"}).Error
			} else {
				err = target.Create(&models.DebugCaptureChunk{CaptureID: "old", AttemptID: "a", Part: "body", Direction: "request", Data: []byte("extra"), Encoding: "identity"}).Error
			}
			if err != nil {
				t.Fatal(err)
			}
			pool, _ := target.DB()
			_ = pool.Close()
			if err := MigrateCaptureDatabase(sourcePath, targetPath); err == nil {
				t.Fatal("accepted extra child")
			}
			if !source.Migrator().HasTable("debug_captures") {
				t.Fatal("deleted source")
			}
		})
	}
}

func TestSameCaptureFile(t *testing.T) {
	dir := t.TempDir()
	mainPath := filepath.Join(dir, "main db.sqlite")
	other := filepath.Join(dir, "other.db")
	link := filepath.Join(dir, "link.db")
	hardlink := filepath.Join(dir, "hardlink.db")
	if err := os.WriteFile(mainPath, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(mainPath, link); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(mainPath, hardlink); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(other, nil, 0600); err != nil {
		t.Fatal(err)
	}
	fileURI := (&url.URL{Scheme: "file", Path: mainPath}).String()
	for _, tc := range []struct {
		dsn, path string
		want      bool
	}{{mainPath, mainPath, true}, {fileURI, link, true}, {mainPath, hardlink, true}, {mainPath, other, false}, {mainPath, filepath.Join(dir, "missing"), false}, {":memory:", other, false}, {"file:memdb?mode=memory&cache=shared", other, false}} {
		got, err := SameCaptureFile(tc.dsn, tc.path)
		if err != nil || got != tc.want {
			t.Errorf("SameCaptureFile(%q,%q)=%v,%v want %v", tc.dsn, tc.path, got, err, tc.want)
		}
	}
	if _, err := SameCaptureFile("postgres://server/db", other); err == nil {
		t.Fatal("unsupported DSN accepted")
	}
}
