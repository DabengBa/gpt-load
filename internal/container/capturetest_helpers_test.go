//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package container

import (
	"path/filepath"
	"testing"

	"gorm.io/gorm"

	"gpt-load/internal/storage"
)

func openTestCaptureDatabase(t *testing.T) *gorm.DB {
	t.Helper()
	db, err := storage.OpenCaptureDatabase(filepath.Join(t.TempDir(), "capture.db"))
	if err != nil {
		t.Fatalf("OpenCaptureDatabase() error = %v", err)
	}
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatalf("capture db.DB() error = %v", err)
	}
	t.Cleanup(func() { _ = sqlDB.Close() })
	return db
}
