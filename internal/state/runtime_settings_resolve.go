package state

import (
	"fmt"
	"time"
)

func applyRuntimeSettingsFirst(resolved *RuntimeSettings, key string, value any) (bool, error) {
	switch key {
	case SettingFirstByteTimeout:
		seconds, err := positiveWholeSeconds(key, value)
		if err != nil {
			return true, err
		}
		resolved.FirstByteTimeout = time.Duration(seconds) * time.Second
	case SettingRequestTimeout:
		seconds, err := positiveWholeSeconds(key, value)
		if err != nil {
			return true, err
		}
		resolved.RequestTimeout = time.Duration(seconds) * time.Second
	case SettingStreamTotalTimeout:
		seconds, err := nonNegativeWholeSeconds(key, value)
		if err != nil {
			return true, err
		}
		duration := time.Duration(seconds) * time.Second
		resolved.StreamTotalTimeout = &duration
	case SettingStreamIdleTimeout:
		seconds, err := positiveWholeSeconds(key, value)
		if err != nil {
			return true, err
		}
		resolved.StreamIdleTimeout = time.Duration(seconds) * time.Second
	case SettingHeaderRules:
		rules, err := parseHeaderRules(value)
		if err != nil {
			return true, err
		}
		resolved.HeaderRules = rules
	case SettingCORS:
		cors, err := parseCORSConfig(value)
		if err != nil {
			return true, err
		}
		resolved.CORS = cors
	case SettingResponseHeaderRules:
		rules, err := parseResponseHeaderRules(value)
		if err != nil {
			return true, err
		}
		resolved.ResponseHeaderRules = rules
	case SettingRetryCount:
		count, err := nonNegativeWholeNumber(key, value)
		if err != nil {
			return true, err
		}
		resolved.RetryCount = count
	case SettingFailoverTimeoutSeconds, SettingRecoveryDurationSeconds:
		seconds, err := positiveWholeSeconds(key, value)
		if err != nil {
			return true, err
		}
		if key == SettingFailoverTimeoutSeconds {
			resolved.FailoverTimeoutSeconds = int(seconds)
		} else {
			resolved.RecoveryDurationSeconds = int(seconds)
		}
	case SettingRetryBudgetPercent:
		percent, err := wholeNumberInRange(key, value, 0, 100)
		if err != nil {
			return true, err
		}
		resolved.RetryBudgetPercent = percent
	case SettingFirstProviderAttempts:
		attempts, err := wholeNumberInRange(key, value, 1, maxFirstProviderAttempts)
		if err != nil {
			return true, err
		}
		resolved.FirstProviderAttempts = attempts
	default:
		return false, nil
	}
	return true, nil
}

func applyRuntimeSettingsSecond(resolved *RuntimeSettings, key string, value any) (bool, error) {
	switch key {
	case SettingRouteStrategy:
		strategy, err := parseRouteStrategy(value)
		if err != nil {
			return true, err
		}
		resolved.RouteStrategy = strategy
	case SettingBlacklistThreshold:
		threshold, err := nonNegativeWholeNumber(key, value)
		if err != nil {
			return true, err
		}
		resolved.BlacklistThreshold = threshold
	case SettingBlacklistReleaseSeconds:
		seconds, err := positiveWholeSeconds(key, value)
		if err != nil {
			return true, err
		}
		resolved.BlacklistReleaseSeconds = int(seconds)
	default:
		return false, nil
	}
	return true, nil
}

func applyRuntimeSettingsThird(resolved *RuntimeSettings, key string, value any) error {
	switch key {
	case SettingAffinityEnabled:
		value, err := strictBoolean(key, value)
		if err != nil {
			return err
		}
		resolved.AffinityEnabled = value
	case SettingResponsesWebsocketEnabled:
		value, err := strictBoolean(key, value)
		if err != nil {
			return err
		}
		resolved.ResponsesWebsocketEnabled = value
	case SettingAffinityTTL:
		seconds, err := positiveWholeSeconds(key, value)
		if err != nil {
			return err
		}
		resolved.AffinityTTL = time.Duration(seconds) * time.Second
	case SettingAffinityCapacity:
		capacity, err := wholeNumberInRange(key, value, 1, maxAffinityCapacity)
		if err != nil {
			return err
		}
		resolved.AffinityCapacity = capacity
	case SettingRequestLogRetentionDays:
		days, err := wholeNumberInRange(
			key,
			value,
			minRequestLogRetentionDays,
			maxRequestLogRetentionDays,
		)
		if err != nil {
			return err
		}
		resolved.RequestLogRetentionDays = days
	case SettingModelsDevAutoSyncEnabled:
		value, err := strictBoolean(key, value)
		if err != nil {
			return err
		}
		resolved.ModelsDevAutoSyncEnabled = value
	default:
		return fmt.Errorf("unknown runtime setting %q", key)
	}
	return nil
}
