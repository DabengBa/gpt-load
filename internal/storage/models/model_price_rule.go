package models

import "gorm.io/gorm"

// ModelPriceRule stores one wildcard or prefix pricing rule. ChannelID is empty
// for rules that apply across all channels.
type ModelPriceRule struct {
	ID                                     uint   `gorm:"primaryKey;autoIncrement"`
	ChannelID                              string `gorm:"type:varchar(64);not null;default:'';uniqueIndex:idx_model_price_rules_channel_pattern,priority:1"`
	Pattern                                string `gorm:"type:varchar(255);not null;uniqueIndex:idx_model_price_rules_channel_pattern,priority:2"`
	Priority                               int    `gorm:"not null;default:0"`
	InputPriceNanoUSDPerMillionTokens      *int64 `gorm:"column:input_price_nano_usd_per_million_tokens;check:chk_model_price_rule_input_nano,input_price_nano_usd_per_million_tokens IS NULL OR input_price_nano_usd_per_million_tokens >= 0"`
	OutputPriceNanoUSDPerMillionTokens     *int64 `gorm:"column:output_price_nano_usd_per_million_tokens;check:chk_model_price_rule_output_nano,output_price_nano_usd_per_million_tokens IS NULL OR output_price_nano_usd_per_million_tokens >= 0"`
	CacheReadPriceNanoUSDPerMillionTokens  *int64 `gorm:"column:cache_read_price_nano_usd_per_million_tokens;check:chk_model_price_rule_cache_read_nano,cache_read_price_nano_usd_per_million_tokens IS NULL OR cache_read_price_nano_usd_per_million_tokens >= 0"`
	CacheWritePriceNanoUSDPerMillionTokens *int64 `gorm:"column:cache_write_price_nano_usd_per_million_tokens;check:chk_model_price_rule_cache_write_nano,cache_write_price_nano_usd_per_million_tokens IS NULL OR cache_write_price_nano_usd_per_million_tokens >= 0"`
	ContextPriceTiers                      JSON   `gorm:"type:json"`
	ModePriceSchedules                     JSON   `gorm:"column:mode_price_schedules;type:json"`
	CreatedAtMS                            int64  `gorm:"column:created_at_ms;not null;autoCreateTime:milli;check:chk_model_price_rule_created_at,created_at_ms >= 0"`
	UpdatedAtMS                            int64  `gorm:"column:updated_at_ms;not null;autoUpdateTime:milli;check:chk_model_price_rule_updated_at,updated_at_ms >= 0"`
}

func (ModelPriceRule) TableName() string {
	return "model_price_rules"
}

func (rule *ModelPriceRule) BeforeSave(_ *gorm.DB) error {
	normalized, err := NormalizeContextPriceTiers(rule.ContextPriceTiers)
	if err != nil {
		return err
	}
	rule.ContextPriceTiers = normalized
	modeSchedules, err := NormalizeModePriceSchedules(rule.ModePriceSchedules)
	if err != nil {
		return err
	}
	rule.ModePriceSchedules = modeSchedules
	return nil
}

func (rule *ModelPriceRule) BeforeCreate(tx *gorm.DB) error {
	if err := normalizeContextPriceTierOnConflict(tx); err != nil {
		return err
	}
	return normalizeModePriceScheduleOnConflict(tx)
}

func (rule *ModelPriceRule) BeforeUpdate(tx *gorm.DB) error {
	if err := normalizeContextPriceTierUpdate(tx); err != nil {
		return err
	}
	return normalizeModePriceScheduleUpdate(tx)
}
