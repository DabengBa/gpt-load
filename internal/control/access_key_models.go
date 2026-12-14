package control

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"time"

	"gpt-load/internal/accessquota"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
	"gpt-load/internal/storage/models"

	"gorm.io/gorm"
)

type AccessKeyCostLimitRuleRequest struct {
	ID            uint             `json:"id,omitempty"`
	Kind          accessquota.Kind `json:"kind"`
	LimitUSD      string           `json:"limit_usd"`
	PeriodSeconds int64            `json:"period_seconds,omitempty"`
}

type OptionalAccessKeyCostLimitRules struct {
	Set    bool
	Values []AccessKeyCostLimitRuleRequest
}

func (value *OptionalAccessKeyCostLimitRules) UnmarshalJSON(data []byte) error {
	if value == nil || bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return app_errors.ErrValidation
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	var decoded []AccessKeyCostLimitRuleRequest
	if err := decoder.Decode(&decoded); err != nil {
		return err
	}
	var trailing json.RawMessage
	if err := decoder.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			return fmt.Errorf("cost limit rules contain multiple JSON values")
		}
		return err
	}
	value.Set = true
	value.Values = decoded
	return nil
}

type AccessKeyCostLimitRule struct {
	ID            uint             `json:"id"`
	Kind          accessquota.Kind `json:"kind"`
	LimitUSD      string           `json:"limit_usd"`
	PeriodSeconds int64            `json:"period_seconds,omitempty"`
}

type AccessKeyCostLimitRuleStatus struct {
	ID                uint                   `json:"id"`
	Kind              accessquota.Kind       `json:"kind"`
	LimitUSD          string                 `json:"limit_usd"`
	UsedUSD           string                 `json:"used_usd"`
	ReservedUSD       string                 `json:"reserved_usd"`
	RemainingUSD      string                 `json:"remaining_usd"`
	Status            accessquota.RuleStatus `json:"status"`
	PeriodSeconds     int64                  `json:"period_seconds,omitempty"`
	WindowStartedAtMS *int64                 `json:"window_started_at_ms,omitempty"`
	WindowEndsAtMS    *int64                 `json:"window_ends_at_ms,omitempty"`
}

type AccessKeyCostLimitStatus struct {
	ObservedAtMS      int64                          `json:"observed_at_ms"`
	Allowed           bool                           `json:"allowed"`
	Recoverable       bool                           `json:"recoverable"`
	NextAvailableAtMS *int64                         `json:"next_available_at_ms"`
	Rules             []AccessKeyCostLimitRuleStatus `json:"rules"`
}

func (value *OptionalRPMLimit) UnmarshalJSON(data []byte) error {
	if value == nil || bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return app_errors.ErrValidation
	}
	var decoded int64
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	value.Set = true
	value.Value = decoded
	return nil
}

type AccessKeyCreateRequest struct {
	Name             string                          `json:"name"`
	Status           *state.AccessKeyStatus          `json:"status"`
	Filters          *AccessKeyFilters               `json:"filters"`
	RPMLimit         OptionalRPMLimit                `json:"rpm_limit"`
	ConcurrencyLimit OptionalConcurrencyLimit        `json:"concurrency_limit"`
	CostLimitRules   OptionalAccessKeyCostLimitRules `json:"cost_limit_rules"`
	ExpiresAtMS      *int64                          `json:"expires_at_ms"`
}

type AccessKeyUpdateRequest struct {
	Name             *string                         `json:"name"`
	Status           *state.AccessKeyStatus          `json:"status"`
	Filters          *AccessKeyFilters               `json:"filters"`
	RPMLimit         OptionalRPMLimit                `json:"rpm_limit"`
	ConcurrencyLimit OptionalConcurrencyLimit        `json:"concurrency_limit"`
	CostLimitRules   OptionalAccessKeyCostLimitRules `json:"cost_limit_rules"`
	ExpiresAtMS      OptionalNullableEpochMS         `json:"expires_at_ms"`
}

type AccessKeyCostLimitResetRequest struct {
	RuleIDs []uint `json:"rule_ids"`
}

func validateOptionalExpiresAtMS(value *int64) error {
	if value == nil {
		return nil
	}
	if err := validateSafeMilliseconds(*value); err != nil {
		return app_errors.ErrValidation
	}
	return nil
}

func validateFutureExpiresAtMS(value *int64, operationStartedAt time.Time) error {
	if value == nil {
		return nil
	}
	operationStartedAtMS, err := safeEpochMilliseconds(operationStartedAt)
	if err != nil {
		return app_errors.ErrInternalServer
	}
	if *value <= operationStartedAtMS {
		return app_errors.ErrValidation
	}
	return nil
}

func cloneOptionalInt64(value *int64) *int64 {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func validateFilterGroupReferences(tx *gorm.DB, groupIDs []uint) error {
	if len(groupIDs) == 0 {
		return nil
	}
	var count int64
	if err := tx.Model(&models.Group{}).Where("id IN ?", groupIDs).Count(&count).Error; err != nil {
		return app_errors.ParseDBError(err)
	}
	if count != int64(len(groupIDs)) {
		return app_errors.ErrValidation
	}
	return nil
}

func validateAccessKeyGroupUpdate(
	tx *gorm.DB,
	current []uint,
	requested []uint,
) error {
	if len(requested) == 0 {
		return nil
	}
	currentSet := make(map[uint]struct{}, len(current))
	for _, groupID := range current {
		currentSet[groupID] = struct{}{}
	}
	var existing []uint
	if err := tx.Model(&models.Group{}).
		Where("id IN ?", requested).
		Pluck("id", &existing).Error; err != nil {
		return app_errors.ParseDBError(err)
	}
	existingSet := make(map[uint]struct{}, len(existing))
	for _, groupID := range existing {
		existingSet[groupID] = struct{}{}
	}
	for _, groupID := range requested {
		if _, exists := existingSet[groupID]; exists {
			continue
		}
		if _, historical := currentSet[groupID]; !historical {
			return app_errors.ErrValidation
		}
	}
	return nil
}

func decodeStoredAccessKeyFilters(raw models.JSON) (AccessKeyFilters, error) {
	if len(raw) == 0 {
		return normalizeAccessKeyFilters(nil)
	}
	var decoded storedAccessKeyFilters
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&decoded); err != nil {
		return AccessKeyFilters{}, err
	}
	var extra any
	if err := decoder.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return AccessKeyFilters{}, fmt.Errorf("multiple JSON values")
		}
		return AccessKeyFilters{}, err
	}
	return normalizeAccessKeyFilters(&AccessKeyFilters{
		Groups: decoded.Groups, Protocols: decoded.Protocols, Models: decoded.Models,
		AllowedCIDRs: decoded.AllowedCIDRs,
	})
}

type AccessKeyFilters struct {
	Groups       []uint              `json:"groups"`
	Protocols    []protocol.Protocol `json:"protocols"`
	Models       []string            `json:"models"`
	AllowedCIDRs []string            `json:"allowed_cidrs"`
}

type OptionalRPMLimit struct {
	Set   bool
	Value int64
}

type OptionalConcurrencyLimit struct {
	Set   bool
	Value int
}

func (value *OptionalConcurrencyLimit) UnmarshalJSON(data []byte) error {
	if value == nil || bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return app_errors.ErrValidation
	}
	if err := json.Unmarshal(data, &value.Value); err != nil {
		return err
	}
	value.Set = true
	return nil
}

type OptionalNullableEpochMS struct {
	Set   bool
	Value *int64
}

func (value *OptionalNullableEpochMS) UnmarshalJSON(data []byte) error {
	if value == nil {
		return app_errors.ErrValidation
	}
	value.Set = true
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		value.Value = nil
		return nil
	}
	var decoded int64
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	value.Value = &decoded
	return nil
}

type AccessKeyMetadata struct {
	ID               uint                      `json:"id"`
	Name             string                    `json:"name"`
	MaskedKey        string                    `json:"masked_key"`
	Status           state.AccessKeyStatus     `json:"status"`
	Filters          AccessKeyFilters          `json:"filters"`
	RPMLimit         int64                     `json:"rpm_limit"`
	ConcurrencyLimit int                       `json:"concurrency_limit"`
	CostLimitRules   []AccessKeyCostLimitRule  `json:"cost_limit_rules"`
	CostLimitStatus  *AccessKeyCostLimitStatus `json:"cost_limit_status,omitempty"`
	ExpiresAtMS      *int64                    `json:"expires_at_ms"`
	CreatedAtMS      int64                     `json:"created_at_ms"`
	UpdatedAtMS      int64                     `json:"updated_at_ms"`
}

type AccessKeyCreateResult struct {
	AccessKeyMetadata
	Key      string `json:"key,omitempty"`
	Replayed bool   `json:"replayed"`
}

type AccessKeyOption struct {
	ID     uint                  `json:"id"`
	Name   string                `json:"name"`
	Status state.AccessKeyStatus `json:"status"`
}

type AccessKeyRevealResult struct {
	ID           uint   `json:"id"`
	Key          string `json:"key"`
	RevealedAtMS int64  `json:"revealed_at_ms"`
}

type accessKeyMetadataRow struct {
	ID               uint
	Name             string
	KeySuffix        string
	Status           string
	Filters          models.JSON
	RPMLimit         int64
	ConcurrencyLimit int
	ExpiresAtMS      *int64
	CreatedAtMS      int64
	UpdatedAtMS      int64
}

type generatedAccessKeyCredential struct {
	Plaintext string
	KeyValue  string
	KeyHash   string
	KeySuffix string
}

const accessKeyPrefix = "sk-gl-"
