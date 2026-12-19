package migrations

import (
	"fmt"

	"gorm.io/gorm"
)

const ID0036 = "0036_model_price_rules"

func Up0036(db *gorm.DB) error {
	if !db.Migrator().HasTable("model_price_rules") {
		if err := db.Exec(`
CREATE TABLE model_price_rules (
	id integer PRIMARY KEY AUTOINCREMENT,
	channel_id varchar(64) NOT NULL DEFAULT '',
	pattern varchar(255) NOT NULL,
	priority integer NOT NULL DEFAULT 0,
	input_price_nano_usd_per_million_tokens integer,
	output_price_nano_usd_per_million_tokens integer,
	cache_read_price_nano_usd_per_million_tokens integer,
	cache_write_price_nano_usd_per_million_tokens integer,
	context_price_tiers json,
	mode_price_schedules json,
	created_at_ms integer NOT NULL,
	updated_at_ms integer NOT NULL,
	CONSTRAINT chk_model_price_rule_input_nano CHECK (input_price_nano_usd_per_million_tokens IS NULL OR input_price_nano_usd_per_million_tokens >= 0),
	CONSTRAINT chk_model_price_rule_output_nano CHECK (output_price_nano_usd_per_million_tokens IS NULL OR output_price_nano_usd_per_million_tokens >= 0),
	CONSTRAINT chk_model_price_rule_cache_read_nano CHECK (cache_read_price_nano_usd_per_million_tokens IS NULL OR cache_read_price_nano_usd_per_million_tokens >= 0),
	CONSTRAINT chk_model_price_rule_cache_write_nano CHECK (cache_write_price_nano_usd_per_million_tokens IS NULL OR cache_write_price_nano_usd_per_million_tokens >= 0),
	CONSTRAINT chk_model_price_rule_created_at CHECK (created_at_ms >= 0),
	CONSTRAINT chk_model_price_rule_updated_at CHECK (updated_at_ms >= 0)
)`).Error; err != nil {
			return fmt.Errorf("create model_price_rules: %w", err)
		}
		if err := db.Exec(`CREATE UNIQUE INDEX idx_model_price_rules_channel_pattern ON model_price_rules (channel_id, pattern)`).Error; err != nil {
			return fmt.Errorf("create idx_model_price_rules_channel_pattern: %w", err)
		}
	}
	return Validate0036(db)
}

func Validate0036(db *gorm.DB) error {
	if !db.Migrator().HasTable("model_price_rules") {
		return fmt.Errorf("model_price_rules table missing")
	}
	for _, column := range []string{
		"channel_id",
		"pattern",
		"priority",
		"input_price_nano_usd_per_million_tokens",
		"output_price_nano_usd_per_million_tokens",
		"cache_read_price_nano_usd_per_million_tokens",
		"cache_write_price_nano_usd_per_million_tokens",
		"context_price_tiers",
		"mode_price_schedules",
		"created_at_ms",
		"updated_at_ms",
	} {
		if !db.Migrator().HasColumn("model_price_rules", column) {
			return fmt.Errorf("model_price_rules.%s missing", column)
		}
	}
	return nil
}
