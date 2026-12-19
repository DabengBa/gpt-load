package migrations

import (
	"fmt"

	"gorm.io/gorm"
)

const ID0035 = "0035_dispatch_reason_summary"

const dispatchReasonSummaryColumn0035 = "dispatch_reason_summary"

func Up0035(db *gorm.DB) error {
	if !db.Migrator().HasColumn("request_logs", dispatchReasonSummaryColumn0035) {
		if err := db.Exec("ALTER TABLE request_logs ADD COLUMN " + dispatchReasonSummaryColumn0035 + " TEXT NOT NULL DEFAULT ''").Error; err != nil {
			return fmt.Errorf("add request_logs.%s: %w", dispatchReasonSummaryColumn0035, err)
		}
	}
	return Validate0035(db)
}

func Validate0035(db *gorm.DB) error {
	if !db.Migrator().HasColumn("request_logs", dispatchReasonSummaryColumn0035) {
		return fmt.Errorf("request_logs.%s missing", dispatchReasonSummaryColumn0035)
	}
	return nil
}
