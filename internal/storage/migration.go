package storage

import (
	"context"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"gorm.io/gorm"

	"gpt-load/internal/storage/dbtx"
	migrationfiles "gpt-load/internal/storage/migrations"
)

const (
	migrationLedgerTable       = "schema_migrations"
	initialSchemaSentinelTable = "groups"
)

var migrationIDPattern = regexp.MustCompile(`^(\d{4})_[a-z0-9]+(?:_[a-z0-9]+)*$`)

// Retired migration IDs remain in the ledger but are not part of the active chain.
var removedMigrationIDs = map[string]struct{}{
	"0009_price_multipliers": {},
}

// RetiredMigrationIDs returns the retired migration IDs sorted ascending. A
// stored ledger may contain any subset of them: the current chain skips retired
// IDs instead of deleting their ledger rows, so a database that applied one of
// them before its removal keeps the row forever.
func RetiredMigrationIDs() []string {
	ids := make([]string, 0, len(removedMigrationIDs))
	for id := range removedMigrationIDs {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

type schemaMigration struct {
	ID string `gorm:"column:id;type:varchar(255);primaryKey;not null"`
}

func (schemaMigration) TableName() string {
	return migrationLedgerTable
}

type migration struct {
	ID              string
	Up              func(*gorm.DB) error
	Validate        func(*gorm.DB) error
	ValidateCurrent func(*gorm.DB) error
	// FKValidation declares how the post-apply foreign-key check is scoped.
	// A nil value means unknown and conservatively triggers a full check.
	FKValidation *fkValidation
}

var migrations = []migration{
	{
		ID:              migrationfiles.ID0001,
		Up:              migrationfiles.Up0001,
		Validate:        migrationfiles.Validate0001,
		ValidateCurrent: migrationfiles.ValidateCurrent0001,
	},
	{
		ID:       migrationfiles.ID0002,
		Up:       migrationfiles.Up0002,
		Validate: migrationfiles.Validate0002,
	},
	{
		ID:       migrationfiles.ID0004,
		Up:       migrationfiles.Up0004,
		Validate: migrationfiles.Validate0004,
	},
	{
		ID:       migrationfiles.ID0005,
		Up:       migrationfiles.Up0005,
		Validate: migrationfiles.Validate0005,
	},
	{
		ID:           migrationfiles.ID0006,
		Up:           migrationfiles.Up0006,
		Validate:     migrationfiles.Validate0006,
		FKValidation: fkValidationParents("request_logs"),
	},
	{
		ID:       migrationfiles.ID0007,
		Up:       migrationfiles.Up0007,
		Validate: migrationfiles.Validate0007,
	},
	{
		ID:       migrationfiles.ID0008,
		Up:       migrationfiles.Up0008,
		Validate: migrationfiles.Validate0008,
	},

	{
		ID:       migrationfiles.ID0010,
		Up:       migrationfiles.Up0010,
		Validate: migrationfiles.Validate0010,
	},
	{
		ID:              migrationfiles.ID0011,
		Up:              migrationfiles.Up0011,
		Validate:        migrationfiles.Validate0011,
		ValidateCurrent: migrationfiles.ValidateCurrent0011,
	},
	{
		ID:       migrationfiles.ID0012,
		Up:       migrationfiles.Up0012,
		Validate: migrationfiles.Validate0012,
	},
	{
		ID:       migrationfiles.ID0013,
		Up:       migrationfiles.Up0013,
		Validate: migrationfiles.Validate0013,
	},
	{
		ID:       migrationfiles.ID0014,
		Up:       migrationfiles.Up0014,
		Validate: migrationfiles.Validate0014,
	},
	{
		ID:       migrationfiles.ID0015,
		Up:       migrationfiles.Up0015,
		Validate: migrationfiles.Validate0015,
	},
	{
		ID:       migrationfiles.ID0016,
		Up:       migrationfiles.Up0016,
		Validate: migrationfiles.Validate0016,
	},
	{
		ID:       migrationfiles.ID0017,
		Up:       migrationfiles.Up0017,
		Validate: migrationfiles.Validate0017,
	},
	{
		ID:       migrationfiles.ID0018,
		Up:       migrationfiles.Up0018,
		Validate: migrationfiles.Validate0018,
	},
	{
		ID:       migrationfiles.ID0019,
		Up:       migrationfiles.Up0019,
		Validate: migrationfiles.Validate0019,
	},
	{
		ID:       migrationfiles.ID0020,
		Up:       migrationfiles.Up0020,
		Validate: migrationfiles.Validate0020,
	},
	{
		ID:       migrationfiles.ID0021,
		Up:       migrationfiles.Up0021,
		Validate: migrationfiles.Validate0021,
	},
	{
		ID:              migrationfiles.ID0022,
		Up:              migrationfiles.Up0022,
		Validate:        migrationfiles.Validate0022,
		ValidateCurrent: migrationfiles.ValidateCurrent0022,
	},
	{
		ID:           migrationfiles.ID0023,
		Up:           migrationfiles.Up0023,
		Validate:     migrationfiles.Validate0023,
		FKValidation: fkValidationParents("request_logs"),
	},
	{
		ID:              migrationfiles.ID0024,
		Up:              migrationfiles.Up0024,
		Validate:        migrationfiles.Validate0024,
		ValidateCurrent: migrationfiles.ValidateCurrent0024,
	},
	{
		ID:       migrationfiles.ID0025,
		Up:       migrationfiles.Up0025,
		Validate: migrationfiles.Validate0025,
	},
	{
		ID:       migrationfiles.ID0026,
		Up:       migrationfiles.Up0026,
		Validate: migrationfiles.Validate0026,
	},
	{
		ID:       migrationfiles.ID0027,
		Up:       migrationfiles.Up0027,
		Validate: migrationfiles.Validate0027,
	},
	{
		ID:       migrationfiles.ID0028,
		Up:       migrationfiles.Up0028,
		Validate: migrationfiles.Validate0028,
	},
	{ID: migrationfiles.ID0029, Up: migrationfiles.Up0029, Validate: migrationfiles.Validate0029, FKValidation: fkValidationParents("groups")},
	{ID: migrationfiles.ID0030, Up: migrationfiles.Up0030, Validate: migrationfiles.Validate0030},
	{ID: migrationfiles.ID0031, Up: migrationfiles.Up0031, Validate: migrationfiles.Validate0031},
	{ID: migrationfiles.ID0032, Up: migrationfiles.Up0032, Validate: migrationfiles.Validate0032, FKValidation: fkValidationSkip()},
	{ID: migrationfiles.ID0033, Up: migrationfiles.Up0033, Validate: migrationfiles.Validate0033, FKValidation: fkValidationSkip()},
	{ID: migrationfiles.ID0034, Up: migrationfiles.Up0034, Validate: migrationfiles.Validate0034, FKValidation: fkValidationSkip()},
	{ID: migrationfiles.ID0035, Up: migrationfiles.Up0035, Validate: migrationfiles.Validate0035, FKValidation: fkValidationSkip()},
	{ID: migrationfiles.ID0036, Up: migrationfiles.Up0036, Validate: migrationfiles.Validate0036, FKValidation: fkValidationSkip()},
}

func applyMigrations(db *gorm.DB) error {
	entries := append([]migration(nil), migrations...)
	for i := range entries {
		if entries[i].ID == migrationfiles.ID0012 || entries[i].ID == migrationfiles.ID0026 {
			entries[i].Up = func(*gorm.DB) error { return nil }
			entries[i].Validate = func(*gorm.DB) error { return nil }
		}
	}
	return applyMigrationRegistryWithCaptureSplit(db, entries, true)
}

func applyMigrationRegistry(db *gorm.DB, entries []migration) error {
	return applyMigrationRegistryWithCaptureSplit(db, entries, false)
}

func applyMigrationRegistryWithCaptureSplit(db *gorm.DB, entries []migration, split bool) error {
	if db == nil {
		return fmt.Errorf("apply migrations: db is nil")
	}
	if db.Dialector == nil {
		return fmt.Errorf("apply migrations: database dialector is nil")
	}
	if err := validateMigrationRegistry(entries); err != nil {
		return err
	}

	if !strings.EqualFold(db.Name(), "sqlite") {
		return fmt.Errorf("apply migrations: unsupported database driver %q", db.Name())
	}
	return dbtx.Run(context.Background(), db, dbtx.Options{
		Mode:      dbtx.Write,
		Operation: "database migration",
	}, func(transaction *gorm.DB) error {
		if split {
			if err := removeEmptyCaptureTables(transaction); err != nil {
				return err
			}
		}
		return applyMigrationsLocked(transaction, entries)
	})
}

func validateMigrationRegistry(entries []migration) error {
	previousNumber := 0
	for index, entry := range entries {
		position := index + 1
		matches := migrationIDPattern.FindStringSubmatch(entry.ID)
		if len(matches) != 2 {
			return fmt.Errorf("migration registry entry %d has invalid ID %q", position, entry.ID)
		}
		number, err := strconv.Atoi(matches[1])
		if err != nil || number <= previousNumber || (index == 0 && number != 1) {
			return fmt.Errorf(
				"migration registry entry %d has non-increasing ID %q",
				position,
				entry.ID,
			)
		}
		previousNumber = number
		if entry.Up == nil || entry.Validate == nil {
			return fmt.Errorf("migration registry entry %d (%s) is incomplete", position, entry.ID)
		}
	}
	return nil
}

func removeEmptyCaptureTables(db *gorm.DB) error {
	for _, table := range []string{"debug_capture_chunks", "debug_capture_attempts", "debug_captures"} {
		if !db.Migrator().HasTable(table) {
			continue
		}
		var count int64
		if err := db.Table(table).Count(&count).Error; err != nil {
			return err
		}
		if count != 0 {
			return fmt.Errorf("main database contains unmigrated capture data in %s; run offline migration", table)
		}
	}
	for _, table := range []string{"debug_capture_chunks", "debug_capture_attempts", "debug_captures"} {
		if db.Migrator().HasTable(table) {
			if err := db.Migrator().DropTable(table); err != nil {
				return err
			}
		}
	}
	return nil
}

func applyMigrationsLocked(db *gorm.DB, entries []migration) error {
	hadMigrationLedger := db.Migrator().HasTable(migrationLedgerTable)
	if !hadMigrationLedger {
		if db.Migrator().HasTable(initialSchemaSentinelTable) {
			return fmt.Errorf(
				"initialize database schema: %s table already exists",
				initialSchemaSentinelTable,
			)
		}
		if err := db.AutoMigrate(&schemaMigration{}); err != nil {
			return fmt.Errorf("create schema_migrations: %w", err)
		}
	}

	var applied []string
	if err := db.Table(migrationLedgerTable).Order("id ASC").Pluck("id", &applied).Error; err != nil {
		return fmt.Errorf("read schema_migrations: %w", err)
	}
	activeApplied := applied[:0]
	for _, id := range applied {
		if _, removed := removedMigrationIDs[id]; !removed {
			activeApplied = append(activeApplied, id)
		}
	}
	applied = activeApplied
	for index, id := range applied {
		if index >= len(entries) || entries[index].ID != id {
			return fmt.Errorf("schema_migrations contains unknown or non-contiguous migration %q", id)
		}
	}
	for index, id := range applied {
		validator := entries[index].Validate
		if entries[index].ValidateCurrent != nil {
			validator = entries[index].ValidateCurrent
		}
		if err := validator(db); err != nil {
			return fmt.Errorf("validate applied migration %s: %w", id, err)
		}
	}

	pending := entries[len(applied):]
	if len(pending) == 0 {
		return nil
	}
	for _, entry := range pending {
		if err := applyMigration(db, entry); err != nil {
			return err
		}
	}
	if len(applied) == 0 && len(pending) > 0 && pending[0].ID == migrations[0].ID {
		if err := db.Exec("INSERT INTO system_settings (key, value, updated_at_ms) VALUES (?, ?, ?)", "stream_total_timeout", "0", 0).Error; err != nil {
			return fmt.Errorf("initialize stream timeout: %w", err)
		}
	}
	full, tables, err := mergeFKValidations(db, pending)
	if err != nil {
		return err
	}
	if full {
		return validateMigrationForeignKeys(db)
	}
	return validateMigrationForeignKeysScoped(db, tables)
}

func applyMigration(db *gorm.DB, entry migration) error {
	apply := func(tx *gorm.DB) error {
		if err := entry.Up(tx); err != nil {
			return fmt.Errorf("apply migration %s: %w", entry.ID, err)
		}
		if entry.Validate != nil {
			if err := entry.Validate(tx); err != nil {
				return fmt.Errorf("validate migration %s: %w", entry.ID, err)
			}
		}
		if err := tx.Create(&schemaMigration{ID: entry.ID}).Error; err != nil {
			return fmt.Errorf("record migration %s: %w", entry.ID, err)
		}
		return nil
	}

	// The outer BEGIN IMMEDIATE transaction provides SQLite's all-or-nothing
	// migration behavior.
	return apply(db)
}

// AutoMigrate applies every pending migration before the application starts.
func AutoMigrate(db *gorm.DB) error {
	return applyMigrations(db)
}
