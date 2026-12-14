package control

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"time"

	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/utils"

	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
	"gpt-load/internal/storage/models"

	"gorm.io/gorm"
)

type storedAccessKeyFilters struct {
	Groups       []uint              `json:"groups"`
	Protocols    []protocol.Protocol `json:"protocols"`
	Models       []string            `json:"models"`
	AllowedCIDRs []string            `json:"allowed_cidrs,omitempty"`
}

func (s *Service) newAccessKeyRow(
	name string,
	filters AccessKeyFilters,
	rpmLimit int64,
) (models.AccessKey, string, error) {
	encodedFilters, err := encodeStoredAccessKeyFilters(filters)
	if err != nil {
		return models.AccessKey{}, "", fmt.Errorf("encode access key filters: %w", err)
	}
	credential, err := s.generateAccessKeyCredential()
	if err != nil {
		return models.AccessKey{}, "", err
	}
	return models.AccessKey{
		Name:      name,
		KeyValue:  credential.KeyValue,
		KeyHash:   credential.KeyHash,
		KeySuffix: credential.KeySuffix,
		Status:    string(state.AccessKeyStatusActive),
		Filters:   models.JSON(encodedFilters),
		RPMLimit:  rpmLimit,
	}, credential.Plaintext, nil
}

func (s *Service) generateAccessKeyCredential() (generatedAccessKeyCredential, error) {
	randomBytes := make([]byte, 16)
	if _, err := io.ReadFull(s.random, randomBytes); err != nil {
		return generatedAccessKeyCredential{}, fmt.Errorf("generate access key: %w", err)
	}
	plaintext := accessKeyPrefix + hex.EncodeToString(randomBytes)
	ciphertext, err := s.encryption.Encrypt(plaintext)
	if err != nil {
		return generatedAccessKeyCredential{}, fmt.Errorf("encrypt access key: %w", err)
	}
	return generatedAccessKeyCredential{
		Plaintext: plaintext,
		KeyValue:  ciphertext,
		KeyHash:   s.encryption.Hash(plaintext),
		KeySuffix: plaintext[len(plaintext)-4:],
	}, nil
}

type normalizedAccessKeyCreate struct {
	name             string
	filters          AccessKeyFilters
	rpmLimit         int64
	concurrencyLimit int
	costLimitRules   []normalizedAccessKeyCostLimitRule
	status           state.AccessKeyStatus
	expiresAtMS      *int64
}

func normalizeAccessKeyCreateRequest(
	request AccessKeyCreateRequest,
) (normalizedAccessKeyCreate, error) {
	name, err := normalizeAccessKeyName(request.Name)
	if err != nil {
		return normalizedAccessKeyCreate{}, err
	}
	filters, err := normalizeAccessKeyFilters(request.Filters)
	if err != nil {
		return normalizedAccessKeyCreate{}, err
	}
	rpmLimit, err := normalizeRPMLimit(request.RPMLimit, 0)
	if err != nil {
		return normalizedAccessKeyCreate{}, err
	}
	if request.ConcurrencyLimit.Value < 0 {
		return normalizedAccessKeyCreate{}, app_errors.ErrValidation
	}
	costLimitRules, err := normalizeAccessKeyCostLimitRules(request.CostLimitRules, false)
	if err != nil {
		return normalizedAccessKeyCreate{}, err
	}
	status := state.AccessKeyStatusActive
	if request.Status != nil {
		status = *request.Status
	}
	if status != state.AccessKeyStatusActive && status != state.AccessKeyStatusDisabled {
		return normalizedAccessKeyCreate{}, app_errors.ErrValidation
	}
	if err := validateOptionalExpiresAtMS(request.ExpiresAtMS); err != nil {
		return normalizedAccessKeyCreate{}, err
	}

	return normalizedAccessKeyCreate{
		name: name, filters: filters, rpmLimit: rpmLimit, concurrencyLimit: request.ConcurrencyLimit.Value,
		costLimitRules: costLimitRules, status: status,
		expiresAtMS: request.ExpiresAtMS,
	}, nil
}

type accessKeyCreateMutation struct {
	metadata  AccessKeyMetadata
	plaintext string
}

// mutateCreateAccessKey is the single mutation core shared by the plain
// writeConfig entry and the idempotent Mutate seam. `now` is supplied by the
// caller so the idempotent path can pin validation to the operation start.
func (s *Service) mutateCreateAccessKey(
	tx *gorm.DB,
	normalized normalizedAccessKeyCreate,
	now time.Time,
) (accessKeyCreateMutation, error) {
	if err := validateFutureExpiresAtMS(normalized.expiresAtMS, now); err != nil {
		return accessKeyCreateMutation{}, err
	}
	if err := validateFilterGroupReferences(tx, normalized.filters.Groups); err != nil {
		return accessKeyCreateMutation{}, err
	}
	row, plaintext, err := s.newAccessKeyRow(
		normalized.name, normalized.filters, normalized.rpmLimit,
	)
	if err != nil {
		return accessKeyCreateMutation{}, err
	}

	row.Status = string(normalized.status)
	row.ConcurrencyLimit = normalized.concurrencyLimit
	row.ExpiresAtMS = cloneOptionalInt64(normalized.expiresAtMS)
	if err := tx.Create(&row).Error; err != nil {
		return accessKeyCreateMutation{}, app_errors.ParseDBError(err)
	}
	persistedCostLimitRules, err := createAccessKeyCostLimitRules(
		tx, row.ID, normalized.costLimitRules,
	)
	if err != nil {
		return accessKeyCreateMutation{}, err
	}
	metadata, err := mapAccessKeyMetadataRow(accessKeyMetadataRow{
		ID: row.ID, Name: row.Name, KeySuffix: row.KeySuffix,

		Status: row.Status, Filters: row.Filters, RPMLimit: row.RPMLimit, ConcurrencyLimit: row.ConcurrencyLimit,
		ExpiresAtMS: row.ExpiresAtMS,
		CreatedAtMS: row.CreatedAtMS, UpdatedAtMS: row.UpdatedAtMS,
	})
	if err != nil {
		return accessKeyCreateMutation{}, err
	}
	metadata.CostLimitRules = mapAccessKeyCostLimitRules(persistedCostLimitRules)
	return accessKeyCreateMutation{metadata: metadata, plaintext: plaintext}, nil
}

func (s *Service) CreateAccessKey(
	ctx context.Context,
	request AccessKeyCreateRequest,
) (AccessKeyCreateResult, error) {
	normalized, err := normalizeAccessKeyCreateRequest(request)
	if err != nil {
		return AccessKeyCreateResult{}, err
	}
	var result AccessKeyCreateResult
	_, err = s.writeConfig(ctx, func(tx *gorm.DB) error {
		mutation, err := s.mutateCreateAccessKey(tx, normalized, s.now())
		if err != nil {
			return err
		}
		result = AccessKeyCreateResult{
			AccessKeyMetadata: mutation.metadata,
			Key:               mutation.plaintext,
		}
		return nil
	}, nil)
	if err != nil {
		return AccessKeyCreateResult{}, err
	}
	return result, nil
}

func (s *Service) UpdateAccessKey(
	ctx context.Context,
	id uint,
	request AccessKeyUpdateRequest,
) (AccessKeyMetadata, error) {
	if id == 0 || (request.Name == nil && request.Status == nil && request.Filters == nil &&
		!request.RPMLimit.Set && !request.ConcurrencyLimit.Set && !request.CostLimitRules.Set && !request.ExpiresAtMS.Set) {
		return AccessKeyMetadata{}, app_errors.ErrBadRequest
	}
	if _, err := normalizeRPMLimit(request.RPMLimit, 0); err != nil {
		return AccessKeyMetadata{}, err
	}
	if request.ConcurrencyLimit.Value < 0 {
		return AccessKeyMetadata{}, app_errors.ErrValidation
	}
	if request.ExpiresAtMS.Set {
		if err := validateOptionalExpiresAtMS(request.ExpiresAtMS.Value); err != nil {
			return AccessKeyMetadata{}, err
		}
	}

	var desiredCostLimitRules []normalizedAccessKeyCostLimitRule
	if request.CostLimitRules.Set {
		var err error
		desiredCostLimitRules, err = normalizeAccessKeyCostLimitRules(request.CostLimitRules, true)
		if err != nil {
			return AccessKeyMetadata{}, err
		}
	}

	var name *string
	if request.Name != nil {
		normalized, err := normalizeAccessKeyName(*request.Name)
		if err != nil {
			return AccessKeyMetadata{}, err
		}
		name = &normalized
	}
	if request.Status != nil &&
		*request.Status != state.AccessKeyStatusActive &&
		*request.Status != state.AccessKeyStatusDisabled {
		return AccessKeyMetadata{}, app_errors.ErrValidation
	}
	var filters *AccessKeyFilters
	var encodedFilters []byte
	if request.Filters != nil {
		normalized, err := normalizeAccessKeyFilters(request.Filters)
		if err != nil {
			return AccessKeyMetadata{}, err
		}
		encoded, err := encodeStoredAccessKeyFilters(normalized)
		if err != nil {
			return AccessKeyMetadata{}, fmt.Errorf("encode access key filters: %w", err)
		}
		filters = &normalized
		encodedFilters = encoded
	}

	var result AccessKeyMetadata
	var err error
	_, err = s.writeConfig(ctx, func(tx *gorm.DB) error {
		if request.ExpiresAtMS.Set {
			if err := validateFutureExpiresAtMS(request.ExpiresAtMS.Value, s.now()); err != nil {
				return err
			}
		}
		var row accessKeyMetadataRow
		if err := tx.Model(&models.AccessKey{}).
			Select(
				"id", "name", "key_suffix", "status", "filters", "rpm_limit", "concurrency_limit", "expires_at_ms",
				"created_at_ms", "updated_at_ms",
			).
			Where("id = ?", id).
			Take(&row).Error; err != nil {
			return app_errors.ParseDBError(err)
		}
		if !validAccessKeySuffix(row.KeySuffix) {
			return fmt.Errorf(
				"access key %d has invalid persisted suffix: %w",
				row.ID,
				app_errors.ErrInternalServer,
			)
		}
		currentFilters, err := decodeStoredAccessKeyFilters(row.Filters)
		if err != nil {
			return fmt.Errorf("decode access key %d filters: %w", row.ID, err)
		}
		if filters != nil {
			if err := validateAccessKeyGroupUpdate(
				tx,
				currentFilters.Groups,
				filters.Groups,
			); err != nil {
				return err
			}
		}
		status := state.AccessKeyStatus(row.Status)
		if status != state.AccessKeyStatusActive && status != state.AccessKeyStatusDisabled {
			return fmt.Errorf("access key %d has invalid status", row.ID)
		}

		updates := make(map[string]any, 5)

		if name != nil {
			row.Name = *name
			updates["name"] = row.Name
		}
		if request.Status != nil {
			status = *request.Status
			updates["status"] = string(status)
		}
		if filters != nil {
			currentFilters = *filters
			updates["filters"] = models.JSON(encodedFilters)
		}
		if request.RPMLimit.Set {
			row.RPMLimit = request.RPMLimit.Value
			updates["rpm_limit"] = row.RPMLimit
		}
		if request.ConcurrencyLimit.Set {
			row.ConcurrencyLimit = request.ConcurrencyLimit.Value
			updates["concurrency_limit"] = row.ConcurrencyLimit
		}
		if request.ExpiresAtMS.Set {
			row.ExpiresAtMS = cloneOptionalInt64(request.ExpiresAtMS.Value)
			updates["expires_at_ms"] = row.ExpiresAtMS
		}
		if len(updates) > 0 {
			if err := tx.Model(&models.AccessKey{}).
				Where("id = ?", row.ID).
				Updates(updates).Error; err != nil {
				return app_errors.ParseDBError(err)
			}
		}
		var costLimitRows []models.AccessKeyCostLimitRule
		if request.CostLimitRules.Set {
			costLimitRows, err = reconcileAccessKeyCostLimitRules(tx, row.ID, desiredCostLimitRules)
		} else {
			costLimitRows, err = loadAccessKeyCostLimitRuleRows(tx, row.ID)
		}
		if err != nil {
			return err
		}
		if err := tx.Model(&models.AccessKey{}).
			Select(
				"id", "name", "key_suffix", "status", "filters", "rpm_limit", "concurrency_limit", "expires_at_ms",
				"created_at_ms", "updated_at_ms",
			).
			Where("id = ?", row.ID).
			Take(&row).Error; err != nil {
			return app_errors.ParseDBError(err)
		}
		result, err = mapAccessKeyMetadataRow(row)
		if err == nil {
			result.CostLimitRules = mapAccessKeyCostLimitRules(costLimitRows)
		}
		return err
	}, nil)
	if err != nil {
		return AccessKeyMetadata{}, err
	}
	return result, nil
}

func (s *Service) ListAccessKeyOptions(ctx context.Context) ([]AccessKeyOption, error) {
	var rows []AccessKeyOption
	if err := s.db.WithContext(ctx).
		Model(&models.AccessKey{}).
		Select("id", "name", "status").
		Order("id ASC").
		Scan(&rows).Error; err != nil {
		return nil, app_errors.ParseDBError(err)
	}
	for _, row := range rows {
		if row.Status != state.AccessKeyStatusActive &&
			row.Status != state.AccessKeyStatusDisabled {
			return nil, fmt.Errorf(
				"access key %d has invalid status: %w",
				row.ID,
				app_errors.ErrInternalServer,
			)
		}
	}
	return rows, nil
}

func (s *Service) RevealAccessKey(
	ctx context.Context,
	id uint,
) (AccessKeyRevealResult, error) {
	if id == 0 {
		return AccessKeyRevealResult{}, app_errors.ErrBadRequest
	}
	var row struct {
		ID       uint
		KeyValue string
	}
	if err := s.db.WithContext(ctx).
		Model(&models.AccessKey{}).
		Select("id", "key_value").
		Where("id = ?", id).
		Take(&row).Error; err != nil {
		return AccessKeyRevealResult{}, app_errors.ParseDBError(err)
	}
	plaintext, err := s.encryption.Decrypt(row.KeyValue)
	if err != nil || !validAccessKeyPlaintext(plaintext) {
		return AccessKeyRevealResult{}, fmt.Errorf(
			"reveal access key %d: %w",
			row.ID,
			app_errors.ErrInternalServer,
		)
	}
	revealedAtMS, err := safeEpochMilliseconds(s.now())
	if err != nil {
		return AccessKeyRevealResult{}, app_errors.ErrInternalServer
	}
	return AccessKeyRevealResult{
		ID:           row.ID,
		Key:          plaintext,
		RevealedAtMS: revealedAtMS,
	}, nil
}

func mapAccessKeyMetadataRow(row accessKeyMetadataRow) (AccessKeyMetadata, error) {
	if err := validateSafeMilliseconds(row.CreatedAtMS); err != nil {
		return AccessKeyMetadata{}, fmt.Errorf(
			"access key %d has invalid created_at_ms: %w",
			row.ID,
			app_errors.ErrInternalServer,
		)
	}
	if err := validateSafeMilliseconds(row.UpdatedAtMS); err != nil {
		return AccessKeyMetadata{}, fmt.Errorf(
			"access key %d has invalid updated_at_ms: %w",
			row.ID,
			app_errors.ErrInternalServer,
		)
	}
	if err := validateOptionalExpiresAtMS(row.ExpiresAtMS); err != nil {
		return AccessKeyMetadata{}, fmt.Errorf(
			"access key %d has invalid expires_at_ms: %w",
			row.ID,
			app_errors.ErrInternalServer,
		)
	}
	status := state.AccessKeyStatus(row.Status)
	if status != state.AccessKeyStatusActive && status != state.AccessKeyStatusDisabled {
		return AccessKeyMetadata{}, fmt.Errorf(
			"access key %d has invalid status: %w",
			row.ID,
			app_errors.ErrInternalServer,
		)
	}
	if !validAccessKeySuffix(row.KeySuffix) {
		return AccessKeyMetadata{}, fmt.Errorf(
			"access key %d has invalid persisted suffix: %w",
			row.ID,
			app_errors.ErrInternalServer,
		)
	}
	filters, err := decodeStoredAccessKeyFilters(row.Filters)
	if err != nil {
		return AccessKeyMetadata{}, fmt.Errorf(
			"decode access key %d filters: %w",
			row.ID,
			app_errors.ErrInternalServer,
		)
	}
	return AccessKeyMetadata{

		ID: row.ID, Name: row.Name,
		MaskedKey: maskedAccessKey(row.KeySuffix),
		Status:    status, Filters: filters, RPMLimit: row.RPMLimit, ConcurrencyLimit: row.ConcurrencyLimit,
		ExpiresAtMS:    cloneOptionalInt64(row.ExpiresAtMS),
		CostLimitRules: []AccessKeyCostLimitRule{},
		CreatedAtMS:    row.CreatedAtMS, UpdatedAtMS: row.UpdatedAtMS,
	}, nil
}

func maskedAccessKey(suffix string) string {
	return accessKeyPrefix + "****" + suffix
}

func validAccessKeySuffix(value string) bool {
	if len(value) != 4 {
		return false
	}
	for _, character := range []byte(value) {
		if character < '0' || character > '9' && character < 'a' || character > 'f' {
			return false
		}
	}
	return true
}

func validAccessKeyPlaintext(value string) bool {
	if len(value) != len(accessKeyPrefix)+32 ||
		!strings.HasPrefix(value, accessKeyPrefix) {
		return false
	}
	for _, character := range []byte(strings.TrimPrefix(value, accessKeyPrefix)) {
		if character < '0' || character > '9' && character < 'a' || character > 'f' {
			return false
		}
	}
	return true
}

func (s *Service) DeleteAccessKey(ctx context.Context, id uint) error {
	if id == 0 {
		return app_errors.ErrBadRequest
	}
	_, err := s.writeConfig(ctx, func(tx *gorm.DB) error {
		var row models.AccessKey
		if err := tx.Select("id").First(&row, id).Error; err != nil {
			return app_errors.ParseDBError(err)
		}
		if err := tx.Delete(&row).Error; err != nil {
			return app_errors.ParseDBError(err)
		}
		return nil
	}, nil)
	return err
}

func normalizeAccessKeyName(raw string) (string, error) {
	normalized, err := normalizeGroupName(&raw)
	if err != nil {
		return "", err
	}
	return *normalized, nil
}

func normalizeRPMLimit(value OptionalRPMLimit, defaultValue int64) (int64, error) {
	if !value.Set {
		return defaultValue, nil
	}
	if value.Value < 0 {
		return 0, app_errors.ErrValidation
	}
	return value.Value, nil
}

func normalizeAccessKeyFilters(input *AccessKeyFilters) (AccessKeyFilters, error) {
	result := AccessKeyFilters{
		Groups: make([]uint, 0), Protocols: make([]protocol.Protocol, 0),
		Models: make([]string, 0), AllowedCIDRs: make([]string, 0),
	}
	if input == nil {
		return result, nil
	}

	seenGroups := make(map[uint]struct{}, len(input.Groups))
	for _, groupID := range input.Groups {
		if groupID == 0 {
			return AccessKeyFilters{}, app_errors.ErrValidation
		}
		if _, duplicate := seenGroups[groupID]; duplicate {
			continue
		}
		seenGroups[groupID] = struct{}{}
		result.Groups = append(result.Groups, groupID)
	}
	seenProtocols := make(map[protocol.Protocol]struct{}, len(input.Protocols))
	for _, value := range input.Protocols {
		if !value.DataPlaneEnabled() {
			return AccessKeyFilters{}, app_errors.ErrValidation
		}
		seenProtocols[value] = struct{}{}
	}
	for _, value := range protocol.DataPlaneProtocols() {
		if _, exists := seenProtocols[value]; exists {
			result.Protocols = append(result.Protocols, value)
		}
	}
	seenModels := make(map[string]struct{}, len(input.Models))
	for _, value := range input.Models {
		normalized := strings.TrimSpace(value)
		if normalized == "" {
			return AccessKeyFilters{}, app_errors.ErrValidation
		}
		if _, duplicate := seenModels[normalized]; duplicate {
			continue
		}
		seenModels[normalized] = struct{}{}
		result.Models = append(result.Models, normalized)
	}
	allowedCIDRs, _, err := utils.NormalizeAllowedCIDRs(input.AllowedCIDRs)
	if err != nil {
		return AccessKeyFilters{}, app_errors.ErrValidation
	}
	result.AllowedCIDRs = allowedCIDRs
	return result, nil
}

func encodeStoredAccessKeyFilters(filters AccessKeyFilters) ([]byte, error) {
	return json.Marshal(storedAccessKeyFilters(filters))
}
