package migrations

import (
	"fmt"

	"gorm.io/gorm"
)

const ID0032 = "0032_thinking_tokens"

func Up0032(db *gorm.DB) error {
	for table, column := range map[string]string{
		"request_logs":              "thinking_tokens",
		"usage_aggregation_journal": "thinking_tokens",
		"usage_stats":               "thinking_tokens",
	} {
		if !db.Migrator().HasColumn(table, column) {
			if err := db.Exec("ALTER TABLE " + table + " ADD COLUMN " + column + " integer").Error; err != nil {
				return err
			}
		}
	}
	return Validate0032(db)
}

func Validate0032(db *gorm.DB) error {
	for table, column := range map[string]string{
		"request_logs":              "thinking_tokens",
		"usage_aggregation_journal": "thinking_tokens",
		"usage_stats":               "thinking_tokens",
	} {
		if !db.Migrator().HasColumn(table, column) {
			return fmt.Errorf("thinking token column %s.%s missing", table, column)
		}
	}
	return nil
}
