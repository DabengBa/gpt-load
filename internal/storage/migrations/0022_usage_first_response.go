package migrations

import (
	"fmt"
	"strconv"
	"strings"

	"gorm.io/gorm"
)

const ID0022 = "0022_usage_first_response"

var usageFirstResponseTables0022 = []struct {
	table, totalConstraint, sampleConstraint string
}{
	{"usage_aggregation_journal", "chk_usage_journal_first_response_total", "chk_usage_journal_first_response_samples"},
	{"usage_stats", "chk_usage_stat_first_response_total", "chk_usage_stat_first_response_samples"},
}

var usageFirstResponseCanonicalDefinitions0022 = map[string]string{
	"first_response_ms_total":     `BIGINT NOT NULL DEFAULT 0 CONSTRAINT %s CHECK ("first_response_ms_total" >= 0)`,
	"first_response_sample_count": `BIGINT NOT NULL DEFAULT 0 CONSTRAINT %s CHECK ("first_response_sample_count" >= 0 AND "first_response_sample_count" <= "request_count")`,
}

// Up0022 adds durable first-response aggregates to the usage persistence tables.
func Up0022(db *gorm.DB) error {
	if db == nil || db.Dialector == nil {
		return fmt.Errorf("usage first response migration: database is nil")
	}
	if !strings.EqualFold(db.Dialector.Name(), "sqlite") {
		return fmt.Errorf("usage first response migration: unsupported database driver %q", db.Dialector.Name())
	}
	for _, table := range usageFirstResponseTables0022 {
		if !db.Migrator().HasTable(table.table) {
			return fmt.Errorf("usage first response migration: table %q is missing", table.table)
		}
		if err := ensureUsageFirstResponseColumn0022(db, table.table, "first_response_ms_total", table.totalConstraint); err != nil {
			return err
		}
		if err := ensureUsageFirstResponseColumn0022(db, table.table, "first_response_sample_count", table.sampleConstraint); err != nil {
			return err
		}
	}
	return Validate0022(db)
}

func ensureUsageFirstResponseColumn0022(db *gorm.DB, table, column, constraint string) error {
	if !db.Migrator().HasColumn(table, column) {
		expression := quoteUsageFirstResponseIdentifier0022(column) + " >= 0"
		if column == "first_response_sample_count" {
			expression += " AND " + quoteUsageFirstResponseIdentifier0022(column) + " <= " + quoteUsageFirstResponseIdentifier0022("request_count")
		}
		statement := fmt.Sprintf(
			"ALTER TABLE %s ADD COLUMN %s BIGINT NOT NULL DEFAULT 0 CONSTRAINT %s CHECK (%s)",
			quoteUsageFirstResponseIdentifier0022(table),
			quoteUsageFirstResponseIdentifier0022(column),
			quoteUsageFirstResponseIdentifier0022(constraint),
			expression,
		)
		if err := db.Exec(statement).Error; err != nil {
			return fmt.Errorf("add %s.%s: %w", table, column, err)
		}
	}
	if db.Migrator().HasConstraint(table, constraint) {
		return nil
	}
	return fmt.Errorf("%s.%s constraint %q is missing", table, column, constraint)
}

// Validate0022 verifies both first-response aggregates are complete and bounded.
func Validate0022(db *gorm.DB) error {
	return validate0022(db, false)
}

// ValidateCurrent0022 verifies the applied 0022 schema without rescanning
// historical rows. Up0022 installs write-time CHECK constraints covering the
// same bounds and validated every existing row when it ran; the full
// Validate0022 remains available as the legacy fallback.
func ValidateCurrent0022(db *gorm.DB) error {
	return validate0022(db, true)
}

func validate0022(db *gorm.DB, skipHistoricalScan bool) error {
	if db == nil || db.Dialector == nil {
		return fmt.Errorf("validate usage first response migration: database is nil")
	}
	for _, table := range usageFirstResponseTables0022 {
		if !db.Migrator().HasTable(table.table) {
			return fmt.Errorf("validate usage first response migration: table %q is missing", table.table)
		}
		for _, definition := range []struct {
			column, constraint string
		}{
			{"first_response_ms_total", table.totalConstraint},
			{"first_response_sample_count", table.sampleConstraint},
		} {
			if err := validateUsageFirstResponseColumn0022(db, table.table, definition.column, definition.constraint, skipHistoricalScan); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateUsageFirstResponseColumn0022(db *gorm.DB, table, column, constraint string, skipHistoricalScan bool) error {
	columns, err := db.Migrator().ColumnTypes(table)
	if err != nil {
		return fmt.Errorf("inspect %s.%s: %w", table, column, err)
	}
	found := false
	for _, definition := range columns {
		if !strings.EqualFold(definition.Name(), column) {
			continue
		}
		found = true
		if !strings.Contains(strings.ToLower(definition.DatabaseTypeName()), "int") {
			return fmt.Errorf("%s.%s is not integer", table, column)
		}
		if nullable, known := definition.Nullable(); !known || nullable {
			return fmt.Errorf("%s.%s is nullable", table, column)
		}
		defaultValue, known := definition.DefaultValue()
		if strings.EqualFold(db.Dialector.Name(), "sqlite") {
			if err := db.Raw("SELECT dflt_value FROM pragma_table_info(?) WHERE name = ?", table, column).Scan(&defaultValue).Error; err != nil {
				return fmt.Errorf("inspect %s.%s default: %w", table, column, err)
			}
			known = defaultValue != ""
		}
		defaultValue = strings.Trim(strings.Split(defaultValue, "::")[0], "()' \"")
		value, parseErr := strconv.ParseInt(defaultValue, 10, 64)
		if !known || parseErr != nil || value != 0 {
			return fmt.Errorf("%s.%s has invalid default %q (known %t)", table, column, defaultValue, known)
		}
	}
	if !found {
		return fmt.Errorf("%s.%s is missing", table, column)
	}
	if !db.Migrator().HasConstraint(table, constraint) {
		return fmt.Errorf("%s.%s constraint %q is missing", table, column, constraint)
	}
	canonical, ok := usageFirstResponseCanonicalDefinitions0022[column]
	if !ok {
		return fmt.Errorf("%s.%s has no canonical definition", table, column)
	}
	if err := canonicalCheckMatches(db, table, constraint, fmt.Sprintf(canonical, constraint)); err != nil {
		return fmt.Errorf("%s.%s constraint has invalid bounds", table, column)
	}
	if skipHistoricalScan {
		return nil
	}
	invalidWhere := column + " IS NULL OR " + column + " < 0"
	if column == "first_response_sample_count" {
		invalidWhere += " OR " + column + " > request_count"
	}
	var invalid int64
	if err := db.Table(table).Where(invalidWhere).Count(&invalid).Error; err != nil {
		return fmt.Errorf("validate %s.%s values: %w", table, column, err)
	}
	if invalid != 0 {
		return fmt.Errorf("%s contains invalid %s values", table, column)
	}
	return nil
}

func quoteUsageFirstResponseIdentifier0022(value string) string {
	return `"` + value + `"`
}
