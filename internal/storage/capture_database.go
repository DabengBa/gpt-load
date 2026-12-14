package storage

import (
	"fmt"
	"net/url"
	"os"
	"path/filepath"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"

	"gpt-load/internal/platform/config"
	migrationfiles "gpt-load/internal/storage/migrations"
)

// SameCaptureFile reports whether the main DSN and capture path identify one file.
func SameCaptureFile(mainDSN, path string) (bool, error) {
	parsed, err := config.ParseDatabaseDSN(mainDSN)
	if err != nil {
		return false, err
	}
	target, err := parseSQLiteTarget(parsed.DSN)
	if err != nil {
		return false, err
	}
	if !target.fileBacked {
		return false, nil
	}
	if path == "" {
		return false, fmt.Errorf("capture database path is empty")
	}
	mainPath, err := filepath.Abs(target.databasePath)
	if err != nil {
		return false, err
	}
	capturePath, err := filepath.Abs(path)
	if err != nil {
		return false, err
	}
	if mainPath == capturePath {
		return true, nil
	}
	mainInfo, err := os.Stat(mainPath)
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	captureInfo, err := os.Stat(capturePath)
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return os.SameFile(mainInfo, captureInfo), nil
}

// OpenCaptureDatabase opens and initializes the separate capture database.
func OpenCaptureDatabase(path string) (*gorm.DB, error) {
	if path == "" {
		return nil, fmt.Errorf("capture database path is empty")
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	target := sqliteTarget{fileBacked: true, databasePath: abs, directory: filepath.Dir(abs)}
	if err := hardenSQLiteRecoverySet(target); err != nil {
		return nil, err
	}
	dsn := (&url.URL{Scheme: "file", Path: filepath.ToSlash(abs), RawQuery: "_pragma=auto_vacuum%28INCREMENTAL%29"}).String()
	dsn, _, err = withSQLiteRuntimeOptions(dsn, true)
	if err != nil {
		return nil, err
	}
	dsn += "&_pragma=synchronous%28NORMAL%29"
	db, err := openDatabase(config.DatabaseDriverSQLite, sqlite.Open(dsn))
	if err != nil {
		return nil, err
	}
	sqlDB, err := db.DB()
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*gorm.DB, error) { _ = sqlDB.Close(); return nil, err }
	if err := db.Exec("PRAGMA auto_vacuum=INCREMENTAL").Error; err != nil {
		return fail(err)
	}
	var mode int
	if err := db.Raw("PRAGMA auto_vacuum").Scan(&mode).Error; err != nil {
		return fail(err)
	}
	if mode != 2 {
		return fail(fmt.Errorf("capture database auto_vacuum = %d, want incremental", mode))
	}
	if err := migrationfiles.Up0012(db); err != nil {
		return fail(err)
	}
	if err := migrationfiles.Up0026(db); err != nil {
		return fail(err)
	}
	if err := verifySQLiteRuntime(db, true, "wal"); err != nil {
		return fail(err)
	}
	if err := hardenSQLiteRecoverySet(target); err != nil {
		return fail(err)
	}
	sqlDB.SetMaxOpenConns(4)
	sqlDB.SetMaxIdleConns(4)
	return db, nil
}
