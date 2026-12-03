package storage

import (
	"fmt"
	"strings"

	"gorm.io/gorm"
)

// fkValidation declares how a pending migration's foreign-key integrity must
// be checked after it is applied. A nil pointer on a registry entry means
// "unknown" and conservatively defaults to a full database check.
//
// Add-only migrations that cannot change referential integrity may opt into
// fkValidationSkip. Migrations that change a relationship may narrow the check
// to the affected parent tables and every table referencing them.
type fkValidation struct {
	skip    bool
	parents []string
}

func fkValidationSkip() *fkValidation {
	return &fkValidation{skip: true}
}

func fkValidationParents(tables ...string) *fkValidation {
	return &fkValidation{parents: tables}
}

// mergeFKValidations combines the FK requirements of every pending migration.
// One unknown entry forces a full database check; otherwise the declared
// parents are resolved to the concrete set of tables to inspect. An empty
// table set means every pending migration was an add-only change and no FK
// check is required.
func mergeFKValidations(db *gorm.DB, entries []migration) (full bool, tables []string, err error) {
	seen := make(map[string]struct{})
	for _, entry := range entries {
		scope := entry.FKValidation
		if scope == nil {
			return true, nil, nil
		}
		if scope.skip {
			continue
		}
		for _, parent := range scope.parents {
			resolved, resolveErr := fkCheckTablesForParent(db, parent)
			if resolveErr != nil {
				return false, nil, resolveErr
			}
			for _, table := range resolved {
				key := strings.ToLower(table)
				if _, ok := seen[key]; ok {
					continue
				}
				seen[key] = struct{}{}
				tables = append(tables, table)
			}
		}
	}
	return false, tables, nil
}

// fkCheckTablesForParent returns the parent table plus every table declaring a
// foreign key that references it. SQLite's foreign_key_check(table) only
// inspects foreign keys owned by that table, so referencing children must be
// checked explicitly to catch orphans introduced by a relationship change.
func fkCheckTablesForParent(db *gorm.DB, parent string) ([]string, error) {
	tables := []string{parent}
	var names []string
	if err := db.Raw("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").Scan(&names).Error; err != nil {
		return nil, fmt.Errorf("list tables for foreign key scope: %w", err)
	}
	type fkRow struct {
		Table string
	}
	for _, name := range names {
		if strings.EqualFold(name, parent) {
			continue
		}
		var fks []fkRow
		if err := db.Raw("PRAGMA foreign_key_list(" + quoteSQLiteIdentifier(name) + ")").Scan(&fks).Error; err != nil {
			return nil, fmt.Errorf("inspect foreign keys of %s: %w", name, err)
		}
		for _, fk := range fks {
			if strings.EqualFold(fk.Table, parent) {
				tables = append(tables, name)
				break
			}
		}
	}
	return tables, nil
}

func quoteSQLiteIdentifier(name string) string {
	return `"` + strings.ReplaceAll(name, `"`, `""`) + `"`
}

// validateMigrationForeignKeys performs SQLite's integrity check for the
// migration that just rewrote schema. It only runs while applying pending
// migrations inside the migration transaction; a start that only revalidates
// the ledger leaves existing rows to SQLite's per-write enforcement.
func validateMigrationForeignKeys(db *gorm.DB) error {
	if db == nil || db.Dialector == nil || db.Dialector.Name() != "sqlite" {
		return nil
	}
	var violations []struct {
		Table string
		RowID int64 `gorm:"column:rowid"`
	}
	if err := db.Raw("PRAGMA foreign_key_check").Scan(&violations).Error; err != nil {
		return fmt.Errorf("validate migration foreign keys: %w", err)
	}
	if len(violations) != 0 {
		return fmt.Errorf("validate migration foreign keys: %d violation(s)", len(violations))
	}
	return nil
}

// validateMigrationForeignKeysScoped checks only the supplied tables. An empty
// table set means every pending migration was an add-only change and no FK
// check is required.
func validateMigrationForeignKeysScoped(db *gorm.DB, tables []string) error {
	if db == nil || db.Dialector == nil || db.Dialector.Name() != "sqlite" || len(tables) == 0 {
		return nil
	}
	type violation struct {
		Table string
		RowID int64 `gorm:"column:rowid"`
	}
	var violations []violation
	for _, table := range tables {
		var rows []violation
		if err := db.Raw("PRAGMA foreign_key_check(" + quoteSQLiteIdentifier(table) + ")").Scan(&rows).Error; err != nil {
			return fmt.Errorf("validate migration foreign keys for %s: %w", table, err)
		}
		violations = append(violations, rows...)
	}
	if len(violations) != 0 {
		return fmt.Errorf("validate migration foreign keys: %d violation(s)", len(violations))
	}
	return nil
}
