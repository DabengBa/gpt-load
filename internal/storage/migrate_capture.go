package storage

import (
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"

	"gpt-load/internal/platform/config"
	migrationfiles "gpt-load/internal/storage/migrations"
)

type captureMigrationTable struct {
	name, columns, selectColumns, filter string
}

var captureMigrationTables = []captureMigrationTable{
	{"debug_captures", "id,request_id,access_key_id,protocol,operation,metadata,created_at_ms,expires_at_ms,state,error,terminal_at_ms", "id,request_id,access_key_id,protocol,operation,metadata,created_at_ms,expires_at_ms,CASE WHEN state='active' THEN 'failed' ELSE state END,CASE WHEN state='active' THEN 'interrupted by offline migration' ELSE error END,CASE WHEN state='active' THEN ? ELSE terminal_at_ms END", "expires_at_ms > ?"},
	{"debug_capture_attempts", "id,capture_id,sequence,metadata,started_at_ms,completed_at_ms,state,error", "id,capture_id,sequence,metadata,started_at_ms,CASE WHEN state='active' THEN ? ELSE completed_at_ms END,CASE WHEN state='active' THEN 'failed' ELSE state END,CASE WHEN state='active' THEN 'interrupted by offline migration' ELSE error END", "EXISTS (SELECT 1 FROM debug_captures WHERE debug_captures.id = debug_capture_attempts.capture_id AND debug_captures.expires_at_ms > ?)"},
	{"debug_capture_chunks", "id,capture_id,attempt_id,part,direction,encoding,data,created_at_ms", "id,capture_id,attempt_id,part,direction,encoding,data,created_at_ms", "EXISTS (SELECT 1 FROM debug_captures WHERE debug_captures.id = debug_capture_chunks.capture_id AND debug_captures.expires_at_ms > ?)"},
}

// MigrateCaptureDatabase moves unexpired legacy captures while the service is stopped.
// A migration marker ties a published destination to its source and cutoff.
func MigrateCaptureDatabase(mainDSN, path string) error {
	return migrateCaptureDatabase(mainDSN, path)
}

func migrateCaptureDatabase(mainDSN, path string) (retErr error) {
	sourcePath, destPath, err := captureMigrationPaths(mainDSN, path)
	if err != nil {
		return err
	}
	source, err := Open(mainDSN)
	if err != nil {
		return err
	}
	sourcePool, err := source.DB()
	if err != nil {
		return err
	}
	defer func() { _ = sourcePool.Close() }() // Preserve the migration error.
	if !source.Migrator().HasTable("debug_captures") {
		if source.Migrator().HasTable("debug_capture_attempts") || source.Migrator().HasTable("debug_capture_chunks") {
			return errors.New("capture migration: partial source schema")
		}
		return nil
	}
	for _, table := range captureMigrationTables {
		if !source.Migrator().HasTable(table.name) {
			return fmt.Errorf("capture migration: missing %s", table.name)
		}
	}
	_, statErr := os.Lstat(destPath)
	if statErr == nil {
		return resumeCaptureMigration(source, sourcePath, destPath)
	}
	if !os.IsNotExist(statErr) {
		return statErr
	}
	return publishCaptureMigration(source, sourcePath, destPath)
}

func captureMigrationPaths(mainDSN, path string) (string, string, error) {
	parsed, err := config.ParseDatabaseDSN(mainDSN)
	if err != nil {
		return "", "", err
	}
	target, err := parseSQLiteTarget(parsed.DSN)
	if err != nil {
		return "", "", err
	}
	if !target.fileBacked || path == "" {
		return "", "", errors.New("capture migration requires two file paths")
	}
	sourcePath, err := filepath.Abs(target.databasePath)
	if err != nil {
		return "", "", err
	}
	destPath, err := filepath.Abs(path)
	if err != nil {
		return "", "", err
	}
	if sourcePath == destPath {
		return "", "", errors.New("capture migration source and destination must differ")
	}
	if _, err := os.Stat(sourcePath); err != nil {
		return "", "", fmt.Errorf("capture migration source: %w", err)
	}
	if a, e := os.Stat(destPath); e == nil {
		if b, e := os.Stat(sourcePath); e == nil && os.SameFile(a, b) {
			return "", "", errors.New("capture migration source and destination must differ")
		}
	} else if !os.IsNotExist(e) {
		return "", "", e
	}
	return sourcePath, destPath, nil
}

func publishCaptureMigration(source *gorm.DB, sourcePath, destPath string) (retErr error) {
	dir, err := os.MkdirTemp(filepath.Dir(destPath), ".capture-migrate-")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(dir) }() // Preserve the migration error.
	temp := filepath.Join(dir, "capture.db")
	db, err := OpenCaptureDatabase(temp)
	if err != nil {
		return err
	}
	pool, _ := db.DB()
	cutoff := time.Now().UnixMilli()
	err = db.Exec("CREATE TABLE capture_migration (source TEXT NOT NULL, cutoff INTEGER NOT NULL)").Error
	if err == nil {
		err = db.Exec("INSERT INTO capture_migration(source, cutoff) VALUES (?, ?)", sourcePath, cutoff).Error
	}
	if err == nil {
		err = copyCaptureRows(source, db, cutoff, false)
	}
	if err == nil {
		err = copyCaptureRows(source, db, cutoff, true)
	}
	if err == nil {
		err = validateCaptureDatabase(db)
	}
	if err == nil {
		err = db.Exec("PRAGMA wal_checkpoint(TRUNCATE)").Error
	}
	closeErr := pool.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	for _, suffix := range []string{"-wal", "-shm", "-journal"} {
		if _, err := os.Lstat(temp + suffix); err == nil {
			return fmt.Errorf("capture migration: unmerged %s", suffix)
		} else if !os.IsNotExist(err) {
			return err
		}
	}
	file, err := os.Open(temp)
	if err != nil {
		return err
	}
	err = file.Sync()
	_ = file.Close()
	if err != nil {
		return err
	}
	if err := os.Link(temp, destPath); err != nil {
		return fmt.Errorf("publish capture database: %w", err)
	}
	directory, err := os.Open(filepath.Dir(destPath))
	if err != nil {
		return err
	}
	err = directory.Sync()
	_ = directory.Close()
	if err != nil {
		return err
	}
	return finalizeCaptureMigration(source)
}

func resumeCaptureMigration(source *gorm.DB, sourcePath, destPath string) (retErr error) {
	uri := (&url.URL{Scheme: "file", Path: filepath.ToSlash(destPath), RawQuery: "mode=ro"}).String()
	inspection, err := gorm.Open(sqlite.Open(uri), &gorm.Config{Logger: databaseLogger})
	if err != nil {
		return err
	}
	inspectionPool, err := inspection.DB()
	if err != nil {
		return err
	}
	defer func() {
		// Preserve any earlier error; surface close failures on the success path.
		if closeErr := inspectionPool.Close(); closeErr != nil && retErr == nil {
			retErr = closeErr
		}
	}()
	if !inspection.Migrator().HasTable("capture_migration") {
		return errors.New("capture migration: existing destination has no migration marker")
	}
	var marker struct {
		Source string
		Cutoff int64
	}
	var count int64
	if err := inspection.Table("capture_migration").Count(&count).Error; err != nil {
		return err
	}
	if count != 1 {
		return errors.New("capture migration: invalid marker")
	}
	if err := inspection.Table("capture_migration").Take(&marker).Error; err != nil {
		return err
	}
	if marker.Source != sourcePath || marker.Cutoff <= 0 {
		return errors.New("capture migration: destination belongs to another source")
	}
	if err := migrationfiles.Validate0012(inspection); err != nil {
		return err
	}
	if err := migrationfiles.Validate0026(inspection); err != nil {
		return err
	}
	if err := inspectionPool.Close(); err != nil {
		return err
	}
	dest, err := OpenCaptureDatabase(destPath)
	if err != nil {
		return err
	}
	pool, err := dest.DB()
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := pool.Close(); closeErr != nil && retErr == nil {
			retErr = closeErr
		}
	}()
	if err := copyCaptureRows(source, dest, marker.Cutoff, true); err != nil {
		return err
	}
	if err := validateCaptureDatabase(dest); err != nil {
		return err
	}
	if err := finalizeCaptureMigration(source); err != nil {
		return err
	}
	return pool.Close()
}

func finalizeCaptureMigration(source *gorm.DB) error {
	return source.Transaction(func(tx *gorm.DB) error {
		for i := len(captureMigrationTables) - 1; i >= 0; i-- {
			if err := tx.Migrator().DropTable(captureMigrationTables[i].name); err != nil {
				return err
			}
		}
		return nil
	})
}

func copyCaptureRows(source, dest *gorm.DB, cutoff int64, verify bool) error {
	for _, table := range captureMigrationTables {
		selectColumns := table.selectColumns
		if table.name == "debug_capture_chunks" && !source.Migrator().HasColumn(table.name, "encoding") {
			selectColumns = strings.Replace(selectColumns, "encoding", "'identity'", 1)
		}
		args := []any{cutoff}
		if table.name != "debug_capture_chunks" {
			args = append(args, cutoff)
		}
		columns := strings.Split(table.columns, ",")
		placeholders := strings.TrimSuffix(strings.Repeat("?,", len(columns)), ",")
		var lastID any
		for {
			filter := table.filter
			pageArgs := args
			if lastID != nil {
				filter += " AND id > ?"
				pageArgs = append(pageArgs, lastID)
			}
			query := "SELECT " + selectColumns + " FROM " + table.name + " WHERE " + filter + " ORDER BY id LIMIT 128"
			rows, err := source.Raw(query, pageArgs...).Rows()
			if err != nil {
				return err
			}
			batch, err := captureReadBatch(rows, len(columns))
			if err != nil {
				return err
			}
			if len(batch) == 0 {
				break
			}
			lastID = batch[len(batch)-1][0]
			if verify {
				for _, values := range batch {
					conditions := make([]string, len(columns))
					for i, column := range columns {
						conditions[i] = column + " IS ?"
					}
					var n int64
					if err := dest.Raw("SELECT count(*) FROM "+table.name+" WHERE "+strings.Join(conditions, " AND "), values...).Scan(&n).Error; err != nil {
						return err
					}
					if n != 1 {
						return fmt.Errorf("capture migration: destination mismatch in %s id %v", table.name, values[0])
					}
					if table.name == "debug_captures" {
						for _, child := range []string{"debug_capture_attempts", "debug_capture_chunks"} {
							var sourceCount, destCount int64
							if err := source.Table(child).Where("capture_id = ?", values[0]).Count(&sourceCount).Error; err != nil {
								return err
							}
							if err := dest.Table(child).Where("capture_id = ?", values[0]).Count(&destCount).Error; err != nil {
								return err
							}
							if sourceCount != destCount {
								return fmt.Errorf("capture migration: destination child count mismatch in %s for capture %v", child, values[0])
							}
						}
					}
				}
			} else if err := dest.Transaction(func(tx *gorm.DB) error {
				for _, values := range batch {
					if err := tx.Exec("INSERT INTO "+table.name+" ("+table.columns+") VALUES ("+placeholders+")", values...).Error; err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				return err
			}
		}
	}
	return nil
}

func captureReadBatch(rows *sql.Rows, width int) ([][]any, error) {
	defer func() { _ = rows.Close() }() // Preserve the original scan or iteration error.
	var batch [][]any
	for rows.Next() {
		values, pointers := make([]any, width), make([]any, width)
		for i := range values {
			pointers[i] = &values[i]
		}
		if err := rows.Scan(pointers...); err != nil {
			return nil, err
		}
		batch = append(batch, values)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	return batch, nil
}

func validateCaptureDatabase(db *gorm.DB) error {
	var integrity string
	if err := db.Raw("PRAGMA integrity_check").Scan(&integrity).Error; err != nil {
		return err
	}
	if integrity != "ok" {
		return fmt.Errorf("capture migration integrity: %s", integrity)
	}
	rows, err := db.Raw("PRAGMA foreign_key_check").Rows()
	if err != nil {
		return err
	}
	if rows.Next() {
		_ = rows.Close()
		return errors.New("capture migration: foreign key violation")
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	return rows.Close()
}
