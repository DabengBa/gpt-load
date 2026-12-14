package loader

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"

	"gorm.io/gorm"
	"gpt-load/internal/accessquota"
	"gpt-load/internal/platform/utils"
	"gpt-load/internal/state"
	"gpt-load/internal/storage/models"
)

func mapAccessKeys(
	rows []models.AccessKey,
	costLimitRows []models.AccessKeyCostLimitRule,
) ([]state.AccessKeyConfig, error) {
	rulesByAccessKey := make(map[uint][]accessquota.Rule)
	for _, row := range costLimitRows {
		rulesByAccessKey[row.AccessKeyID] = append(rulesByAccessKey[row.AccessKeyID], accessquota.Rule{
			ID: row.ID, Revision: row.RuleRevision, Kind: accessquota.Kind(row.Kind),
			LimitNanoUSD: row.LimitNanoUSD, PeriodSeconds: row.PeriodSeconds,
		})
	}
	result := make([]state.AccessKeyConfig, 0, len(rows))
	for _, row := range rows {
		var filters filterDTO
		if err := decodeFilterJSON(row.Filters, &filters); err != nil {
			return nil, fmt.Errorf("decode access key %d filters: %w", row.ID, err)
		}
		_, allowedPeerCIDRs, err := utils.NormalizeAllowedCIDRs(filters.AllowedCIDRs)
		if err != nil {
			return nil, fmt.Errorf("compile access key %d allowed CIDRs: %w", row.ID, err)
		}
		result = append(result, state.AccessKeyConfig{
			ID: row.ID, Name: row.Name, KeyHash: row.KeyHash, KeySuffix: row.KeySuffix,
			Status: state.AccessKeyStatus(row.Status), Filters: filters.toState(), RPMLimit: row.RPMLimit, ConcurrencyLimit: row.ConcurrencyLimit,
			ExpiresAtMS: cloneInt64Pointer(row.ExpiresAtMS), AllowedPeerCIDRs: allowedPeerCIDRs,
			CostLimitRules: append([]accessquota.Rule(nil), rulesByAccessKey[row.ID]...),
		})
	}
	return result, nil
}

func queryCostLimitStates(
	ctx context.Context,
	db *gorm.DB,
	rules []models.AccessKeyCostLimitRule,
) ([]accessquota.RestoredState, error) {
	accessKeyByRule := make(map[uint]uint, len(rules))
	for _, rule := range rules {
		accessKeyByRule[rule.ID] = rule.AccessKeyID
	}
	var rows []models.AccessKeyCostLimitState
	if err := db.WithContext(ctx).Order("rule_id ASC").Find(&rows).Error; err != nil {
		return nil, fmt.Errorf("query access key cost limit states: %w", err)
	}
	states := make([]accessquota.RestoredState, 0, len(rows))
	for _, row := range rows {
		accessKeyID, exists := accessKeyByRule[row.RuleID]
		if !exists {
			return nil, fmt.Errorf("query access key cost limit states: orphan state for rule %d", row.RuleID)
		}
		states = append(states, accessquota.RestoredState{
			AccessKeyID: accessKeyID, RuleID: row.RuleID,
			RuleRevision: row.RuleRevision, UsedNanoUSD: row.UsedNanoUSD,
			WindowStartedAtMS: cloneInt64Pointer(row.WindowStartedAtMS),
			WindowEndsAtMS:    cloneInt64Pointer(row.WindowEndsAtMS),
			WindowGeneration:  row.WindowGeneration, SnapshotVersion: row.SnapshotVersion,
		})
	}
	return states, nil
}

func cloneEntryCircuitBreaker(value *state.EntryCircuitBreaker) *state.EntryCircuitBreaker {
	if value == nil {
		return nil
	}
	result := &state.EntryCircuitBreaker{}
	if value.BlacklistThreshold != nil {
		v := *value.BlacklistThreshold
		result.BlacklistThreshold = &v
	}
	if value.CooldownSeconds != nil {
		v := *value.CooldownSeconds
		result.CooldownSeconds = &v
	}
	return result
}

func cloneInt64Pointer(value *int64) *int64 {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func mapCredentialConfigs(
	rows []models.Credential,
	groups []models.Group,
) []state.CredentialConfig {
	targets := credentialTargets(groups)
	result := make([]state.CredentialConfig, 0, len(rows))
	for _, row := range rows {
		target := targets[row.GroupID]
		result = append(result, state.CredentialConfig{
			ID: row.ID, GroupID: row.GroupID,
			Version: credentialVersion(row.SecretVersion),
			IdentityGeneration: CredentialIdentityGeneration(
				row.IdentityFingerprint,
				target.channelID,
				target.params,
			),
			Fingerprint: row.Fingerprint,
		})
	}
	return result
}

func mapCredentials(rows []models.Credential, groups []models.Group) []state.CredentialEntry {
	targets := credentialTargets(groups)
	result := make([]state.CredentialEntry, 0, len(rows))
	for _, row := range rows {
		target := targets[row.GroupID]
		result = append(result, state.CredentialEntry{
			ID: row.ID, GroupID: row.GroupID,
			Version: credentialVersion(row.SecretVersion),
			IdentityGeneration: CredentialIdentityGeneration(
				row.IdentityFingerprint,
				target.channelID,
				target.params,
			),
			Fingerprint:    row.Fingerprint,
			EncryptedValue: row.Data,
		})
	}
	return result
}

func credentialVersion(secretVersion uint64) uint64 {
	if secretVersion < 1 {
		return 1
	}
	return secretVersion
}

type credentialTarget struct {
	channelID string
	params    json.RawMessage
}

func credentialTargets(groups []models.Group) map[uint]credentialTarget {
	targets := make(map[uint]credentialTarget, len(groups))
	for _, group := range groups {
		targets[group.ID] = credentialTarget{
			channelID: group.ChannelID,
			params:    append(json.RawMessage(nil), bytes.TrimSpace(group.Params)...),
		}
	}
	return targets
}

// CredentialIdentityGeneration binds durable credential data to its execution
// target so target changes cannot inherit stale runtime health or checkpoints.

func CredentialIdentityGeneration(
	identityFingerprint string,
	channelID string,
	params json.RawMessage,
) uint64 {
	hasher := fnv.New64a()
	_, _ = hasher.Write([]byte(identityFingerprint))
	_, _ = hasher.Write([]byte{0})
	_, _ = hasher.Write([]byte(channelID))
	_, _ = hasher.Write([]byte{0})
	// "api_key\x00" is the fixed authentication identity domain in this digest,
	// not a configurable connection type. Keep these bytes stable so unchanged
	// credentials retain their identity across restarts and checkpoint restores.
	_, _ = hasher.Write([]byte("api_key\x00"))
	_, _ = hasher.Write(bytes.TrimSpace(params))
	generation := hasher.Sum64()
	if generation == 0 {
		return 1
	}
	return generation
}

func cloneWeight(value *int) *int {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}
