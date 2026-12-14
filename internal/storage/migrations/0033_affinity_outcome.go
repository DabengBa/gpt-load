package migrations

import (
	"fmt"

	"gorm.io/gorm"
)

const ID0033 = "0033_affinity_outcome"

var affinityOutcomeColumns0033 = []string{"affinity_outcome", "affinity_fallback_reason", "retry_stop_reason"}

func Up0033(db *gorm.DB) error {
	for _, column := range affinityOutcomeColumns0033 {
		if !db.Migrator().HasColumn("request_logs", column) {
			if err := db.Exec("ALTER TABLE request_logs ADD COLUMN " + column + " TEXT NOT NULL DEFAULT ''").Error; err != nil {
				return fmt.Errorf("add request_logs.%s: %w", column, err)
			}
		}
	}
	return Validate0033(db)
}

func Validate0033(db *gorm.DB) error {
	for _, column := range affinityOutcomeColumns0033 {
		if !db.Migrator().HasColumn("request_logs", column) {
			return fmt.Errorf("request_logs.%s missing", column)
		}
	}
	return nil
}
