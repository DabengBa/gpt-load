// Package loader adapts persisted storage rows into runtime state.
package loader

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"gorm.io/gorm"
	"gorm.io/gorm/clause"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/channel"
	"gpt-load/internal/outboundproxy"
	"gpt-load/internal/platform/config"
	"gpt-load/internal/platform/encryption"

	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
	"gpt-load/internal/storage/models"

	"github.com/sirupsen/logrus"
)

type Loader struct {
	db               *gorm.DB
	manager          *state.Manager
	registry         *state.CredentialRegistry
	channelRegistry  *channel.Registry
	encryption       encryption.Service
	environmentProxy *outboundproxy.Config
	accessQuota      *accessquota.Runtime
}

// NewWithCredentialValidation creates the production loader that verifies
// encrypted credentials before publishing any runtime state.
func NewWithCredentialValidation(
	db *gorm.DB,
	manager *state.Manager,
	registry *state.CredentialRegistry,
	channelRegistry *channel.Registry,
	encryptionService encryption.Service,
	accessQuotas ...*accessquota.Runtime,
) *Loader {
	loader := New(db, manager, registry, channelRegistry)
	loader.encryption = encryptionService
	loader.environmentProxy = outboundproxy.Environment()
	for _, runtime := range accessQuotas {
		if runtime != nil {
			loader.accessQuota = runtime
			break
		}
	}
	return loader
}

type compileRows struct {
	settings       []models.SystemSetting
	groups         []models.Group
	credentials    []models.Credential
	accessKeys     []models.AccessKey
	costLimitRules []models.AccessKeyCostLimitRule
}

// modelDTO decodes a persisted group model route entry. Weight and Priority
// are optional: nil keeps the design defaults (weight 1, priority 1), which
// keeps pre-route-entry rows backward compatible (design I2).
type modelDTO struct {
	ID               string                     `json:"id"`
	Alias            string                     `json:"alias"`
	TestAlias        string                     `json:"test_alias,omitempty"`
	EntryID          string                     `json:"entry_id"`
	ReasoningEffort  string                     `json:"reasoning_effort,omitempty"`
	Weight           *int                       `json:"weight"`
	Priority         *int                       `json:"priority"`
	Enabled          *bool                      `json:"enabled"`
	CircuitBreaker   *state.EntryCircuitBreaker `json:"circuit_breaker"`
	ConcurrencyLimit int                        `json:"concurrency_limit,omitempty"`
}

type filterDTO struct {
	Groups       []uint              `json:"groups"`
	Protocols    []protocol.Protocol `json:"protocols"`
	Models       []string            `json:"models"`
	AllowedCIDRs []string            `json:"allowed_cidrs"`
}

func (f filterDTO) toState() state.FilterSet {
	filters := state.FilterSet{}
	if len(f.Groups) > 0 {
		filters.Groups = make(map[uint]struct{}, len(f.Groups))
		for _, id := range f.Groups {
			filters.Groups[id] = struct{}{}
		}
	}
	if len(f.Protocols) > 0 {
		filters.Protocols = make(map[protocol.Protocol]struct{}, len(f.Protocols))
		for _, p := range f.Protocols {
			filters.Protocols[p] = struct{}{}
		}
	}
	if len(f.Models) > 0 {
		filters.Models = make(map[string]struct{}, len(f.Models))
		for _, model := range f.Models {
			filters.Models[model] = struct{}{}
		}
	}
	return filters
}

func New(
	db *gorm.DB,
	manager *state.Manager,
	registry *state.CredentialRegistry,
	registries ...*channel.Registry,
) *Loader {
	return &Loader{
		db: db, manager: manager, registry: registry,
		channelRegistry: suppliedChannelRegistry(registries),
	}
}

// NewWithAccessQuota creates a loader that restores AccessKey cost-limit state
// before publishing the first configuration snapshot.
func NewWithAccessQuota(
	db *gorm.DB,
	manager *state.Manager,
	registry *state.CredentialRegistry,
	accessQuota *accessquota.Runtime,
	registries ...*channel.Registry,
) *Loader {
	loader := New(db, manager, registry, registries...)
	loader.accessQuota = accessQuota
	return loader
}

func (l *Loader) Load(ctx context.Context) error {
	if l.channelRegistry == nil {
		registry, err := channel.CompileRegistry()
		if err != nil {
			return fmt.Errorf("compile channel registry: %w", err)
		}
		l.channelRegistry = registry
	}
	if err := BackfillTestAliases(ctx, l.db); err != nil {
		return fmt.Errorf("backfill test aliases: %w", err)
	}
	input, entries, costLimitStates, err := l.read(ctx)
	if err != nil {
		return fmt.Errorf("read runtime state: %w", err)
	}

	if err := state.ValidateCredentialEntries(entries); err != nil {
		return fmt.Errorf("validate credentials: %w", err)
	}
	if err := l.validatePersistedCredentials(input, entries); err != nil {
		return err
	}
	if l.accessQuota != nil {
		if err := l.accessQuota.Restore(costLimitStates); err != nil {
			return fmt.Errorf("restore access key cost limits: %w", err)
		}
	}
	snapshot, err := l.manager.Publish(input)
	if err != nil {
		return fmt.Errorf("publish config snapshot: %w", err)
	}
	logrus.WithFields(logrus.Fields{
		"event":    "startup.config_snapshot_publish",
		"revision": snapshot.Revision,
	}).Info("config snapshot published")
	if err := l.registry.ReplaceCredentials(entries); err != nil {
		return fmt.Errorf("replace credential registry: %w", err)
	}
	logrus.WithFields(logrus.Fields{
		"event":       "startup.credential_registry_load",
		"credentials": len(entries),
	}).Info("credential registry loaded")
	return nil
}

// BackfillTestAliases assigns and persists missing test aliases in stable
// group/model order. Existing aliases are never changed; invalid or
// conflicting persisted aliases fail the whole transaction.
func BackfillTestAliases(ctx context.Context, db *gorm.DB) error {
	if db == nil {
		return fmt.Errorf("database is required")
	}
	return db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		return BackfillTestAliasesInTransaction(tx)
	})
}

// BackfillTestAliasesInTransaction uses the caller's transaction so alias
// allocation and the surrounding config mutation commit or roll back together.
func BackfillTestAliasesInTransaction(tx *gorm.DB) error {
	var rows []models.Group
	if err := tx.Order("id ASC").Find(&rows).Error; err != nil {
		return fmt.Errorf("query groups: %w", err)
	}
	configs := make([]state.GroupConfig, 0, len(rows))
	rawStored := make([][]map[string]json.RawMessage, len(rows))
	for index, row := range rows {
		modelsForState, rawFields, err := decodeBackfillModels(row)
		if err != nil {
			return err
		}
		rawStored[index] = rawFields
		configs = append(configs, state.GroupConfig{ID: row.ID, Models: modelsForState})
	}
	if err := state.ValidateTestAliases(configs); err != nil {
		return err
	}

	used := make(map[string]struct{})
	for _, group := range configs {
		for _, model := range group.Models {
			if upstream := strings.TrimSpace(model.ID); upstream != "" {
				used[upstream] = struct{}{}
			}
			if external := state.ExternalModelName(model.ID, model.Alias); external != "" {
				used[external] = struct{}{}
			}
			if model.TestAlias != "" {
				used[model.TestAlias] = struct{}{}
			}
		}
	}
	changedGroups := make([]bool, len(configs))
	for groupIndex := range configs {
		for modelIndex := range configs[groupIndex].Models {
			if configs[groupIndex].Models[modelIndex].TestAlias != "" {
				continue
			}
			alias, err := state.GenerateTestAlias(used)
			if err != nil {
				return fmt.Errorf("group %d model %d: %w", configs[groupIndex].ID, modelIndex, err)
			}
			configs[groupIndex].Models[modelIndex].TestAlias = alias
			rawStored[groupIndex][modelIndex]["test_alias"], _ = json.Marshal(alias)
			used[alias] = struct{}{}
			changedGroups[groupIndex] = true
		}
	}
	for index, row := range rows {
		if !changedGroups[index] {
			continue
		}
		encoded, err := json.Marshal(rawStored[index])
		if err != nil {
			return fmt.Errorf("encode group %d models: %w", row.ID, err)
		}
		if err := tx.Model(&models.Group{}).Where("id = ?", row.ID).Update("models", models.JSON(encoded)).Error; err != nil {
			return fmt.Errorf("persist group %d models: %w", row.ID, err)
		}
	}
	return nil
}

func decodeBackfillModels(row models.Group) ([]state.ModelConfig, []map[string]json.RawMessage, error) {
	var stored []modelDTO
	if err := decodeJSON(row.Models, &stored); err != nil {
		return nil, nil, fmt.Errorf("decode group %d models: %w", row.ID, err)
	}
	var rawStored []map[string]json.RawMessage
	if err := decodeJSON(row.Models, &rawStored); err != nil {
		return nil, nil, fmt.Errorf("decode group %d model fields: %w", row.ID, err)
	}
	modelsForState := make([]state.ModelConfig, 0, len(stored))
	for modelIndex, model := range stored {
		fields := rawStored[modelIndex]
		if rawAlias, exists := fields["test_alias"]; exists {
			if bytes.Equal(bytes.TrimSpace(rawAlias), []byte("null")) {
				return nil, nil, fmt.Errorf("group %d model %d: test alias must be a string", row.ID, modelIndex)
			}
			var alias string
			if err := json.Unmarshal(rawAlias, &alias); err != nil {
				return nil, nil, fmt.Errorf("group %d model %d: decode test alias: %w", row.ID, modelIndex, err)
			}
			if alias != "" {
				model.TestAlias = alias
			}
		}
		modelsForState = append(modelsForState, state.ModelConfig{
			ID: model.ID, Alias: model.Alias, TestAlias: model.TestAlias, EntryID: model.EntryID,
			ReasoningEffort: model.ReasoningEffort,
			Weight:          cloneWeight(model.Weight), Priority: cloneWeight(model.Priority),
			Enabled:          model.Enabled,
			CircuitBreaker:   cloneEntryCircuitBreaker(model.CircuitBreaker),
			ConcurrencyLimit: model.ConcurrencyLimit,
		})
	}
	if err := state.ValidateModelRouteEntries(fmt.Sprintf("group %d", row.ID), modelsForState); err != nil {
		return nil, nil, err
	}
	return modelsForState, rawStored, nil
}

func queryCompileRows(ctx context.Context, db *gorm.DB) (compileRows, error) {
	db = db.WithContext(ctx)
	var rows compileRows
	if err := db.
		Order(clause.OrderBy{Columns: []clause.OrderByColumn{{Column: clause.Column{Name: "key"}}}}).
		Find(&rows.settings).Error; err != nil {
		return compileRows{}, fmt.Errorf("query system settings: %w", err)
	}
	if err := db.Order("id ASC").Find(&rows.groups).Error; err != nil {
		return compileRows{}, fmt.Errorf("query groups: %w", err)
	}
	if err := db.
		Select("id", "group_id", "fingerprint", "identity_fingerprint", "secret_version").
		Order("id ASC").
		Find(&rows.credentials).Error; err != nil {
		return compileRows{}, fmt.Errorf("query credential metadata: %w", err)
	}
	if err := db.
		Select("id", "name", "key_hash", "key_suffix", "status", "filters", "rpm_limit", "concurrency_limit", "expires_at_ms").
		Order("id ASC").
		Find(&rows.accessKeys).Error; err != nil {
		return compileRows{}, fmt.Errorf("query access keys: %w", err)
	}
	if err := db.
		Select("id", "access_key_id", "kind", "limit_nano_usd", "period_seconds", "rule_revision").
		Order("access_key_id ASC, id ASC").
		Find(&rows.costLimitRules).Error; err != nil {
		return compileRows{}, fmt.Errorf("query access key cost limit rules: %w", err)
	}
	return rows, nil
}

func queryCredentials(ctx context.Context, db *gorm.DB) ([]models.Credential, error) {
	var rows []models.Credential
	if err := db.WithContext(ctx).Order("id ASC").Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("query credentials: %w", err)
	}
	return rows, nil
}

// BuildCompileInput maps persisted configuration rows into a runtime compiler input.
func BuildCompileInput(
	ctx context.Context,
	db *gorm.DB,
	registries ...*channel.Registry,
) (state.CompileInput, error) {
	rows, err := queryCompileRows(ctx, db)
	if err != nil {
		return state.CompileInput{}, err
	}
	input, err := mapSystemAndGroups(rows, nil, nil)
	if err != nil {
		return state.CompileInput{}, err
	}
	input.ChannelRegistry, err = selectChannelRegistry(registries)
	if err != nil {
		return state.CompileInput{}, err
	}
	input.Credentials = mapCredentialConfigs(rows.credentials, rows.groups)
	input.AccessKeys, err = mapAccessKeys(rows.accessKeys, rows.costLimitRules)
	if err != nil {
		return state.CompileInput{}, err
	}
	return input, nil
}

// BuildCompileInputWithProxy additionally decrypts data-plane proxy policies.
func BuildCompileInputWithProxy(
	ctx context.Context,
	db *gorm.DB,
	encryptionService encryption.Service,
	environmentProxy *outboundproxy.Config,
	registries ...*channel.Registry,
) (state.CompileInput, error) {
	rows, err := queryCompileRows(ctx, db)
	if err != nil {
		return state.CompileInput{}, err
	}
	input, err := mapSystemAndGroups(rows, encryptionService, environmentProxy)
	if err != nil {
		return state.CompileInput{}, err
	}
	input.ChannelRegistry, err = selectChannelRegistry(registries)
	if err != nil {
		return state.CompileInput{}, err
	}
	input.Credentials = mapCredentialConfigs(rows.credentials, rows.groups)
	input.AccessKeys, err = mapAccessKeys(rows.accessKeys, rows.costLimitRules)
	if err != nil {
		return state.CompileInput{}, err
	}
	return input, nil
}

// BuildGroupCredentialEntries maps persisted credentials for one group.
// Runtime health fields are initialized to their durable baseline.
func BuildGroupCredentialEntries(
	ctx context.Context,
	db *gorm.DB,
	groupID uint,
) ([]state.CredentialEntry, error) {
	if groupID == 0 {
		return nil, fmt.Errorf("group id is required")
	}
	var group models.Group
	if err := db.WithContext(ctx).
		Model(&models.Group{}).
		Select("id", "channel_id", "params").
		Where("id = ?", groupID).
		Take(&group).Error; err != nil {
		return nil, fmt.Errorf("query group %d: %w", groupID, err)
	}
	var rows []models.Credential
	if err := db.WithContext(ctx).
		Where("group_id = ?", groupID).
		Order("id ASC").
		Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("query group %d credentials: %w", groupID, err)
	}
	entries := mapCredentials(rows, []models.Group{group})
	if err := state.ValidateCredentialEntries(entries); err != nil {
		return nil, fmt.Errorf("validate group %d credentials: %w", groupID, err)
	}
	return entries, nil
}

// BuildCredentialEntries maps all persisted credential rows into the exact
// runtime registry representation. It is used to converge runtime state after
// a committed control-plane write could not publish its incremental update.
func BuildCredentialEntries(ctx context.Context, db *gorm.DB) ([]state.CredentialEntry, error) {
	var groups []models.Group
	if err := db.WithContext(ctx).
		Model(&models.Group{}).
		Select("id", "channel_id", "params").
		Order("id ASC").
		Find(&groups).Error; err != nil {
		return nil, fmt.Errorf("query credential targets: %w", err)
	}
	rows, err := queryCredentials(ctx, db)
	if err != nil {
		return nil, err
	}
	entries := mapCredentials(rows, groups)
	if err := state.ValidateCredentialEntries(entries); err != nil {
		return nil, fmt.Errorf("validate credentials: %w", err)
	}
	return entries, nil
}

func (l *Loader) read(
	ctx context.Context,
) (state.CompileInput, []state.CredentialEntry, []accessquota.RestoredState, error) {
	rows, err := queryCompileRows(ctx, l.db)
	if err != nil {
		return state.CompileInput{}, nil, nil, err
	}
	input, err := mapSystemAndGroups(rows, l.encryption, l.environmentProxy)
	if err != nil {
		return state.CompileInput{}, nil, nil, err
	}
	input.ChannelRegistry = l.channelRegistry
	input.Credentials = mapCredentialConfigs(rows.credentials, rows.groups)
	input.AccessKeys, err = mapAccessKeys(rows.accessKeys, rows.costLimitRules)
	if err != nil {
		return state.CompileInput{}, nil, nil, err
	}
	credentials, err := queryCredentials(ctx, l.db)
	if err != nil {
		return state.CompileInput{}, nil, nil, err
	}
	states, err := queryCostLimitStates(ctx, l.db, rows.costLimitRules)
	if err != nil {
		return state.CompileInput{}, nil, nil, err
	}
	entries := mapCredentials(credentials, rows.groups)
	return input, entries, states, nil
}

func decodeJSON(raw models.JSON, target any) error {
	return decodeJSONDocument(raw, target, false)
}

func decodeFilterJSON(raw models.JSON, target *filterDTO) error {
	return decodeJSONDocument(raw, target, true)
}

func decodeJSONDocument(raw models.JSON, target any, disallowUnknownFields bool) error {
	if len(raw) == 0 {
		return nil
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	if disallowUnknownFields {
		decoder.DisallowUnknownFields()
	}
	if err := decoder.Decode(target); err != nil {
		return err
	}
	var extra any
	if err := decoder.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return fmt.Errorf("multiple JSON values")
		}
		return err
	}
	return nil
}

func decodeSettingValue(raw string) (any, error) {
	if !json.Valid([]byte(raw)) {
		return raw, nil
	}
	var value any
	decoder := json.NewDecoder(strings.NewReader(raw))
	decoder.UseNumber()
	if err := decoder.Decode(&value); err != nil {
		return nil, err
	}
	return value, nil
}

func isInternalSystemSetting(key string) bool {
	return strings.HasPrefix(key, models.InternalSystemSettingPrefix) ||
		key == outboundproxy.SystemSettingKey
}

// LoadSystemSettings reads only the persisted system settings used to compile a draft Group.
func LoadSystemSettings(ctx context.Context, db *gorm.DB) (config.Settings, error) {
	var rows []models.SystemSetting
	if err := db.WithContext(ctx).
		Order(clause.OrderBy{Columns: []clause.OrderByColumn{{Column: clause.Column{Name: "key"}}}}).
		Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("query system settings: %w", err)
	}
	return MapSystemSettings(rows)
}

func LoadSystemSettingsAndProxy(
	ctx context.Context,
	db *gorm.DB,
	encryptionService encryption.Service,
) (config.Settings, *outboundproxy.Config, error) {
	var rows []models.SystemSetting
	if err := db.WithContext(ctx).
		Order(clause.OrderBy{Columns: []clause.OrderByColumn{{Column: clause.Column{Name: "key"}}}}).
		Find(&rows).Error; err != nil {
		return nil, nil, fmt.Errorf("query system settings: %w", err)
	}
	settings, err := MapSystemSettings(rows)
	if err != nil {
		return nil, nil, err
	}
	for _, row := range rows {
		if row.Key != outboundproxy.SystemSettingKey {
			continue
		}
		proxyConfig, err := decodePersistedProxy(row.Value, encryptionService)
		if err != nil {
			return nil, nil, fmt.Errorf("decode global proxy config: %w", err)
		}
		return settings, proxyConfig, nil
	}
	return settings, nil, nil
}

// MapSystemSettings maps persisted system setting rows without accessing the database.
func MapSystemSettings(rows []models.SystemSetting) (config.Settings, error) {
	settings := make(config.Settings, len(rows))
	for _, row := range rows {
		if isInternalSystemSetting(row.Key) {
			continue
		}
		value, err := decodeSettingValue(row.Value)
		if err != nil {
			return nil, fmt.Errorf("decode system setting %q: %w", row.Key, err)
		}
		settings[row.Key] = value
	}
	return settings, nil
}

func mapSystemAndGroups(
	rows compileRows,
	encryptionService encryption.Service,
	environmentProxy *outboundproxy.Config,
) (state.CompileInput, error) {
	input := state.CompileInput{
		SystemSettings:   make(config.Settings, len(rows.settings)),
		Groups:           make([]state.GroupConfig, 0, len(rows.groups)),
		EnvironmentProxy: environmentProxy,
	}
	for _, row := range rows.settings {
		if row.Key == outboundproxy.SystemSettingKey {
			config, err := decodePersistedProxy(row.Value, encryptionService)
			if err != nil {
				return state.CompileInput{}, fmt.Errorf("decode global proxy config: %w", err)
			}
			input.GlobalProxy = config
			continue
		}
		if isInternalSystemSetting(row.Key) {
			continue
		}
		value, err := decodeSettingValue(row.Value)
		if err != nil {
			return state.CompileInput{}, fmt.Errorf("decode system setting %q: %w", row.Key, err)
		}
		input.SystemSettings[row.Key] = value
	}
	for _, row := range rows.groups {
		var storedModels []modelDTO
		if err := decodeJSON(row.Models, &storedModels); err != nil {
			return state.CompileInput{}, fmt.Errorf("decode group %d models: %w", row.ID, err)
		}
		settings := make(config.Settings)
		if err := decodeJSON(row.Overrides, &settings); err != nil {
			return state.CompileInput{}, fmt.Errorf("decode group %d overrides: %w", row.ID, err)
		}
		runtimeModels := make([]state.ModelConfig, 0, len(storedModels))
		for _, model := range storedModels {
			runtimeModels = append(runtimeModels, state.ModelConfig{
				ID: model.ID, Alias: model.Alias, TestAlias: model.TestAlias, EntryID: model.EntryID,
				ReasoningEffort: model.ReasoningEffort,
				Weight:          cloneWeight(model.Weight), Priority: cloneWeight(model.Priority),
				Enabled:          model.Enabled,
				CircuitBreaker:   cloneEntryCircuitBreaker(model.CircuitBreaker),
				ConcurrencyLimit: model.ConcurrencyLimit,
			})
		}
		group := state.GroupConfig{
			ID:        row.ID,
			Name:      row.Name,
			ChannelID: channel.ID(row.ChannelID),
			Params:    append(json.RawMessage(nil), row.Params...),
			Models:    runtimeModels,
			Settings:  settings,
			Enabled:   row.Enabled,
		}
		if row.ProxyConfig != nil {
			proxy, err := decodePersistedProxy(*row.ProxyConfig, encryptionService)
			if err != nil {
				return state.CompileInput{}, fmt.Errorf("decode group %d proxy config: %w", row.ID, err)
			}
			group.Proxy = proxy
		}
		input.Groups = append(input.Groups, group)
	}
	return input, nil
}
