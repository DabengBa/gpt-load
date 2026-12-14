package migrations

import (
	"fmt"

	"gorm.io/gorm"
)

const ID0034 = "0034_affinity_outcome"

var affinityOutcomeColumns0034 = []string{"affinity_outcome", "affinity_fallback_reason", "retry_stop_reason"}

func Up0034(db *gorm.DB) error {
	for _, column := range affinityOutcomeColumns0034 {
		if !db.Migrator().HasColumn("request_logs", column) {
			if err := db.Exec("ALTER TABLE request_logs ADD COLUMN " + column + " TEXT NOT NULL DEFAULT ''").Error; err != nil {
				return fmt.Errorf("add request_logs.%s: %w", column, err)
			}
		}
	}
	return Validate0034(db)
}

func Validate0034(db *gorm.DB) error {
	for _, column := range affinityOutcomeColumns0034 {
		if !db.Migrator().HasColumn("request_logs", column) {
			return fmt.Errorf("request_logs.%s missing", column)
		}
	}
	return nil
}
