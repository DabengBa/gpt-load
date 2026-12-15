package storage

import (
	"path/filepath"
	"strings"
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

func TestCaptureMigrationPaginationUsesIDIndex(t *testing.T) {
	dir := t.TempDir()
	source, err := Open(filepath.Join(dir, "main.db"))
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
	for _, table := range captureMigrationTables {
		args := []any{int64(1)}
		if table.name != "debug_capture_chunks" {
			args = append(args, int64(1))
		}
		args = append(args, 0)
		query := "EXPLAIN QUERY PLAN SELECT " + table.selectColumns + " FROM " + table.name + " WHERE " + table.filter + " AND id > ? ORDER BY id LIMIT 128"
		rows, err := source.Raw(query, args...).Rows()
		if err != nil {
			t.Fatal(err)
		}
		var plan []string
		for rows.Next() {
			var id, parent, notUsed int
			var detail string
			if err := rows.Scan(&id, &parent, &notUsed, &detail); err != nil {
				t.Fatal(err)
			}
			plan = append(plan, detail)
		}
		if err := rows.Close(); err != nil {
			t.Fatal(err)
		}
		if joined := strings.Join(plan, "\n"); strings.Contains(joined, "TEMP B-TREE") {
			t.Fatalf("%s pagination sorts instead of using id order:\n%s", table.name, joined)
		}
	}
}
