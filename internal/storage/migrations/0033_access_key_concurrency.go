package migrations

import (
	"fmt"
	"gorm.io/gorm"
)

const ID0033 = "0033_access_key_concurrency"

func Up0033(db *gorm.DB) error {
	if !db.Migrator().HasColumn("access_keys", "concurrency_limit") {
		if err := db.Exec("ALTER TABLE access_keys ADD COLUMN concurrency_limit integer NOT NULL DEFAULT 0").Error; err != nil {
			return err
		}
	}
	return Validate0033(db)
}

func Validate0033(db *gorm.DB) error {
	if !db.Migrator().HasColumn("access_keys", "concurrency_limit") {
		return fmt.Errorf("access_keys.concurrency_limit missing")
	}
	return nil
}
