package state

import (
	"encoding/json"
	"gpt-load/internal/testutil/channeltest"
	"reflect"
	"strings"
	"testing"
	"time"

	"gpt-load/internal/channel"
	"gpt-load/internal/platform/config"
)

func TestRouteStrategyAcceptsOnlyExplicitGlobalPolicies(t *testing.T) {
	const key = "route_strategy"
	if !IsRuntimeSettingKey(key) {
		t.Fatal("route_strategy is not a public runtime setting")
	}
	for _, value := range []string{"native_first", "weighted_mix"} {
		if err := ValidateRuntimeSetting(key, value); err != nil {
			t.Errorf("ValidateRuntimeSetting(%q) error = %v", value, err)
		}
		resolved, err := ResolveRuntimeSettings(config.Settings{key: value})
		if err != nil || string(resolved.RouteStrategy) != value {
			t.Errorf("ResolveRuntimeSettings(%q) = %#v, %v", value, resolved, err)
		}
		if _, err := ResolveGroupRuntimeSettings(DefaultRuntimeSettings(), config.Settings{key: value}); err == nil {
			t.Errorf("Group accepted system-only route_strategy %q", value)
		}
	}
	for _, value := range []any{nil, "", "unknown", "Native_First", " weighted_mix ", true, 1, []any{}, map[string]any{}} {
		if err := ValidateRuntimeSetting(key, value); err == nil {
			t.Errorf("ValidateRuntimeSetting(%#v) accepted invalid route strategy", value)
		}
		if _, err := ResolveRuntimeSettings(config.Settings{key: value}); err == nil {
			t.Errorf("ResolveRuntimeSettings(%#v) accepted invalid route strategy", value)
		}
	}
}

func TestCompilePublishesDefaultRuntimeSettingsWithoutGroups(t *testing.T) {
	snapshot, err := Compile(CompileInput{})
	if err != nil {
		t.Fatal(err)
	}
	want := RuntimeSettings{
		FirstByteTimeout:  120 * time.Second,
		RequestTimeout:    600 * time.Second,
		StreamIdleTimeout: 300 * time.Second,
		HeaderRules:       HeaderRules{Set: map[string]string{}},
		CORS: CORSConfig{
			AllowedMethods: []string{"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"},
			AllowedHeaders: []string{"*"},
			MaxAgeSeconds:  600,
		},
		ResponseHeaderRules:       HeaderRules{Set: map[string]string{}},
		RetryCount:                5,
		FailoverTimeoutSeconds:    30,
		RetryBudgetPercent:        15,
		RecoveryDurationSeconds:   60,
		FirstProviderAttempts:     1,
		RouteStrategy:             RouteStrategyNativeFirst,
		BlacklistThreshold:        3,
		BlacklistReleaseSeconds:   3600,
		AffinityEnabled:           true,
		ResponsesWebsocketEnabled: true,
		AffinityTTL:               time.Hour,
		AffinityCapacity:          10_000,
		RequestLogRetentionDays:   7,
		ModelsDevAutoSyncEnabled:  true,
	}
	if !reflect.DeepEqual(snapshot.Settings, want) {
		t.Fatalf("Settings = %#v, want %#v", snapshot.Settings, want)
	}
}

func TestCORSAndResponseHeaderRulesAreSystemOnlyRuntimeSettings(t *testing.T) {
	for key, value := range map[string]any{
		SettingCORS: map[string]any{
			"enabled":           true,
			"allowed_origins":   []any{"app://obsidian.md", "https://notes.example"},
			"allowed_methods":   []any{"post", "GET"},
			"allowed_headers":   []any{"authorization", "content-type"},
			"exposed_headers":   []any{"x-request-id"},
			"allow_credentials": true,
			"max_age":           json.Number("900"),
		},
		SettingResponseHeaderRules: map[string]any{
			"set":    map[string]any{"x-browser-client": "enabled"},
			"remove": []any{"x-upstream-marker"},
		},
	} {
		if !IsRuntimeSettingKey(key) {
			t.Errorf("IsRuntimeSettingKey(%q) = false", key)
		}
		if err := ValidateRuntimeSetting(key, value); err != nil {
			t.Errorf("ValidateRuntimeSetting(%q) error = %v", key, err)
		}
	}

	resolved, err := ResolveRuntimeSettings(config.Settings{
		SettingCORS: map[string]any{
			"enabled":           true,
			"allowed_origins":   []any{"app://obsidian.md", "https://notes.example"},
			"allowed_methods":   []any{"post", "GET"},
			"allowed_headers":   []any{"authorization", "content-type"},
			"exposed_headers":   []any{"x-request-id"},
			"allow_credentials": true,
			"max_age":           json.Number("900"),
		},
		SettingResponseHeaderRules: map[string]any{
			"set":    map[string]any{"x-browser-client": "enabled"},
			"remove": []any{"x-upstream-marker"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	wantCORS := CORSConfig{
		Enabled:          true,
		AllowedOrigins:   []string{"app://obsidian.md", "https://notes.example"},
		AllowedMethods:   []string{"POST", "GET"},
		AllowedHeaders:   []string{"Authorization", "Content-Type"},
		ExposedHeaders:   []string{"X-Request-Id"},
		AllowCredentials: true,
		MaxAgeSeconds:    900,
	}
	if !reflect.DeepEqual(resolved.CORS, wantCORS) {
		t.Fatalf("CORS = %#v, want %#v", resolved.CORS, wantCORS)
	}
	wantRules := HeaderRules{
		Set:    map[string]string{"X-Browser-Client": "enabled"},
		Remove: []string{"X-Upstream-Marker"},
	}
	if !reflect.DeepEqual(resolved.ResponseHeaderRules, wantRules) {
		t.Fatalf("ResponseHeaderRules = %#v, want %#v", resolved.ResponseHeaderRules, wantRules)
	}

	for _, key := range []string{SettingCORS, SettingResponseHeaderRules} {
		if _, err := ResolveGroupRuntimeSettings(
			resolved,
			config.Settings{key: map[string]any{}},
		); err == nil {
			t.Fatalf("ResolveGroupRuntimeSettings accepted system-only %q", key)
		}
	}
}

func TestCORSValidationRejectsUnsafeOrAmbiguousConfiguration(t *testing.T) {
	validBase := map[string]any{
		"enabled":         true,
		"allowed_origins": []any{"https://notes.example"},
	}
	tests := []struct {
		name  string
		value map[string]any
	}{
		{name: "enabled without origins", value: map[string]any{"enabled": true, "allowed_origins": []any{}}},
		{name: "credentialed wildcard", value: map[string]any{"enabled": true, "allowed_origins": []any{"*"}, "allow_credentials": true}},
		{name: "wildcard mixed with origin", value: map[string]any{"enabled": true, "allowed_origins": []any{"*", "https://notes.example"}}},
		{name: "origin with comma", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://one.example, https://two.example"}}},
		{name: "origin with path", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://notes.example/path"}}},
		{name: "origin without scheme", value: map[string]any{"enabled": true, "allowed_origins": []any{"notes.example"}}},
		{name: "duplicate origin", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://notes.example", "https://notes.example"}}},
		{name: "empty methods", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://notes.example"}, "allowed_methods": []any{}}},
		{name: "wildcard method", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://notes.example"}, "allowed_methods": []any{"*"}}},
		{name: "invalid method", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://notes.example"}, "allowed_methods": []any{"POST\nTRACE"}}},
		{name: "invalid allowed header", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://notes.example"}, "allowed_headers": []any{"Bad Header"}}},
		{name: "negative max age", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://notes.example"}, "max_age": json.Number("-1")}},
		{name: "credentialed wildcard exposed headers", value: map[string]any{"enabled": true, "allowed_origins": []any{"https://notes.example"}, "allow_credentials": true, "exposed_headers": []any{"*"}}},
		{name: "unknown field", value: map[string]any{"enabled": false, "surprise": true}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := ValidateRuntimeSetting(SettingCORS, test.value); err == nil {
				t.Fatalf("ValidateRuntimeSetting accepted %#v", test.value)
			}
		})
	}
	if err := ValidateRuntimeSetting(SettingCORS, validBase); err != nil {
		t.Fatalf("ValidateRuntimeSetting rejected valid CORS config: %v", err)
	}
}

func TestCORSOriginsAreCanonicalizedBeforeDuplicateDetection(t *testing.T) {
	origins, err := parseCORSOrigins([]any{
		"HTTPS://EXAMPLE.COM",
		"http://EXAMPLE.COM:80",
		"https://EXAMPLE.COM:444",
		"https://bücher.example",
		"APP://OBSIDIAN.MD",
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		"https://example.com",
		"http://example.com",
		"https://example.com:444",
		"https://xn--bcher-kva.example",
		"app://obsidian.md",
	}
	if !reflect.DeepEqual(origins, want) {
		t.Fatalf("origins = %#v, want %#v", origins, want)
	}

	if _, err := parseCORSOrigins([]any{
		"HTTPS://EXAMPLE.COM",
		"https://example.com:443",
	}); err == nil || !strings.Contains(err.Error(), "duplicate origin") {
		t.Fatalf("normalized duplicate error = %v, want duplicate origin", err)
	}
}

func TestResponseHeaderRulesRejectTransportAndCORSOwnedHeaders(t *testing.T) {
	for _, name := range []string{
		"Connection",
		"Content-Length",
		"Content-Type",
		"Set-Cookie",
		"Transfer-Encoding",
		"Vary",
		"Access-Control-Allow-Origin",
		"X-GPTLoad-Attempts",
	} {
		for _, section := range []string{"set", "remove"} {
			value := map[string]any{}
			if section == "set" {
				value[section] = map[string]any{name: "value"}
			} else {
				value[section] = []any{name}
			}
			if err := ValidateRuntimeSetting(SettingResponseHeaderRules, value); err == nil {
				t.Errorf("response_header_rules accepted %s %q", section, name)
			}
		}
	}
}

func TestRetryAndBlacklistCountsArePublicAndResolveByGroupPrecedence(t *testing.T) {
	for key, value := range map[string]any{
		SettingRetryCount:         json.Number("9007199254740991"),
		SettingBlacklistThreshold: json.Number("0"),
	} {
		if !IsRuntimeSettingKey(key) {
			t.Errorf("IsRuntimeSettingKey(%q) = false", key)
		}
		if err := ValidateRuntimeSetting(key, value); err != nil {
			t.Errorf("ValidateRuntimeSetting(%q) error = %v", key, err)
		}
	}

	system, err := ResolveRuntimeSettings(config.Settings{
		SettingRetryCount:         json.Number("0"),
		SettingBlacklistThreshold: json.Number("0"),
	})
	if err != nil {
		t.Fatalf("ResolveRuntimeSettings() error = %v", err)
	}
	if system.RetryCount != 0 || system.BlacklistThreshold != 0 {
		t.Fatalf("system policies = %#v", system)
	}
	resolved, err := ResolveGroupRuntimeSettings(system, config.Settings{
		SettingRetryCount:         json.Number("4"),
		SettingBlacklistThreshold: json.Number("5"),
	})
	if err != nil {
		t.Fatalf("ResolveGroupRuntimeSettings() error = %v", err)
	}
	if resolved.BlacklistThreshold != 5 {
		t.Fatalf("group policies = %#v", resolved)
	}
}

func TestRetryCountDefaultsToFiveAttemptsAndPreservesExplicitOverrides(t *testing.T) {
	defaults, err := ResolveRuntimeSettings(nil)
	if err != nil {
		t.Fatal(err)
	}
	if defaults.RetryCount != 5 {
		t.Fatalf("default RetryCount = %d, want 5 (four candidate switches in a five attempt budget)", defaults.RetryCount)
	}

	for _, value := range []json.Number{"0", "7"} {
		global, err := ResolveRuntimeSettings(config.Settings{SettingRetryCount: value})
		if err != nil {
			t.Fatalf("ResolveRuntimeSettings(%s) error = %v", value, err)
		}
		want := int(value[0] - '0')
		if global.RetryCount != want {
			t.Fatalf("global RetryCount = %d, want %d for %s", global.RetryCount, want, value)
		}
	}

}

// first_provider_attempts 是同一供应商（同一分组、凭据、上游模型 Selection）
// 允许的最大实际尝试次数，包含首次执行；默认 1 表示不复用首候选。
func TestFirstProviderAttemptsDefaultsToOneAndAcceptsPositiveOverrides(t *testing.T) {
	defaults, err := ResolveRuntimeSettings(nil)
	if err != nil {
		t.Fatal(err)
	}
	if defaults.FirstProviderAttempts != 1 {
		t.Fatalf("default FirstProviderAttempts = %d, want 1", defaults.FirstProviderAttempts)
	}

	for _, value := range []json.Number{"1", "3"} {
		global, err := ResolveRuntimeSettings(config.Settings{SettingFirstProviderAttempts: value})
		if err != nil {
			t.Fatalf("ResolveRuntimeSettings(%s) error = %v", value, err)
		}
		want := int(value[0] - '0')
		if global.FirstProviderAttempts != want {
			t.Fatalf("global FirstProviderAttempts = %d, want %d for %s", global.FirstProviderAttempts, want, value)
		}
	}
}

// first_provider_attempts 最小为 1：0、负数与非整数必须被拒绝，因为首次执行
// 本身就是一次尝试，无法关闭。
func TestFirstProviderAttemptsRejectsValuesBelowOne(t *testing.T) {
	for _, value := range []any{
		nil,
		json.Number("0"),
		json.Number("-1"),
		json.Number("1.5"),
		json.Number("9007199254740992"),
		"3",
	} {
		if err := ValidateRuntimeSetting(SettingFirstProviderAttempts, value); err == nil {
			t.Errorf("ValidateRuntimeSetting(%#v) accepted invalid value", value)
		}
		if _, err := ResolveRuntimeSettings(config.Settings{SettingFirstProviderAttempts: value}); err == nil {
			t.Errorf("ResolveRuntimeSettings(%#v) accepted invalid value", value)
		}
	}
}

// 历史分组配置里的 retry_count 必须被静默忽略：重试预算只来自系统设置，存量行不能阻止分组加载。
func TestGroupRuntimeSettingsIgnoreLegacyRetryCount(t *testing.T) {
	base := DefaultRuntimeSettings()
	settings := config.Settings{SettingBlacklistThreshold: 5}
	want, err := ResolveGroupRuntimeSettings(base, settings)
	if err != nil {
		t.Fatal(err)
	}
	for _, count := range []int{0, 4} {
		settings[SettingRetryCount] = count
		got, err := ResolveGroupRuntimeSettings(base, settings)
		if err != nil {
			t.Fatalf("legacy retry_count=%d prevented loading: %v", count, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("legacy retry_count=%d changed effective group settings", count)
		}
	}
}

func TestRetryAndBlacklistCountsRejectNegativeOrNonIntegralValues(t *testing.T) {
	for _, key := range []string{SettingRetryCount, SettingBlacklistThreshold} {
		for _, value := range []any{
			nil,
			json.Number("-1"),
			json.Number("1.5"),
			json.Number("9007199254740992"),
			"3",
		} {
			if err := ValidateRuntimeSetting(key, value); err == nil {
				t.Errorf("ValidateRuntimeSetting(%q, %#v) accepted invalid value", key, value)
			}
		}
	}
}

func TestAffinitySettingsArePublicAndGroupEnableIsOverridable(t *testing.T) {
	for key, value := range map[string]any{
		"affinity_enabled":  false,
		"affinity_ttl":      json.Number("7200"),
		"affinity_capacity": json.Number("20000"),
	} {
		if !IsRuntimeSettingKey(key) {
			t.Errorf("IsRuntimeSettingKey(%q) = false", key)
		}
		if err := ValidateRuntimeSetting(key, value); err != nil {
			t.Errorf("ValidateRuntimeSetting(%q) error = %v", key, err)
		}
	}
	global, err := ResolveRuntimeSettings(config.Settings{
		"affinity_enabled":  false,
		"affinity_ttl":      json.Number("7200"),
		"affinity_capacity": json.Number("20000"),
	})
	if err != nil {
		t.Fatalf("ResolveRuntimeSettings() error = %v", err)
	}
	if global.AffinityEnabled || global.AffinityTTL != 2*time.Hour || global.AffinityCapacity != 20_000 {
		t.Fatalf("global affinity settings = %#v", global)
	}
	group, err := ResolveGroupRuntimeSettings(
		global,
		config.Settings{"affinity_enabled": false},
	)
	if err != nil {
		t.Fatalf("ResolveGroupRuntimeSettings() error = %v", err)
	}
	if group.AffinityEnabled {
		t.Fatal("group affinity = true, want explicit false")
	}
	overridden, err := ResolveGroupRuntimeSettings(global, config.Settings{"affinity_enabled": true})
	if err != nil || !overridden.AffinityEnabled {
		t.Fatalf("group affinity override = %#v, %v; want true", overridden, err)
	}
	for _, key := range []string{"affinity_ttl", "affinity_capacity"} {
		if _, err := ResolveGroupRuntimeSettings(global, config.Settings{key: 1}); err == nil {
			t.Fatalf("group accepted system-only %s", key)
		}
	}
}

func TestAffinitySettingsRejectInvalidValues(t *testing.T) {
	for key, values := range map[string][]any{
		SettingAffinityEnabled:  {nil, 0, "true"},
		SettingAffinityTTL:      {json.Number("0"), json.Number("1.5"), "3600"},
		SettingAffinityCapacity: {json.Number("0"), json.Number("1000001"), json.Number("1.5")},
	} {
		for _, value := range values {
			if err := ValidateRuntimeSetting(key, value); err == nil {
				t.Errorf("ValidateRuntimeSetting(%q, %#v) accepted invalid value", key, value)
			}
		}
	}
	for _, value := range []any{nil, 0, "true"} {
		if _, err := ResolveGroupRuntimeSettings(
			DefaultRuntimeSettings(),
			config.Settings{SettingAffinityEnabled: value},
		); err == nil {
			t.Errorf("ResolveGroupRuntimeSettings(%#v) accepted invalid affinity switch", value)
		}
	}
}

func TestModelsDevAutoSyncSettingDefaultsTrueAndIsSystemOnly(t *testing.T) {
	defaults, err := ResolveRuntimeSettings(nil)
	if err != nil {
		t.Fatal(err)
	}
	if !defaults.ModelsDevAutoSyncEnabled {
		t.Fatal("ModelsDevAutoSyncEnabled = false, want default true")
	}

	disabled, err := ResolveRuntimeSettings(config.Settings{
		SettingModelsDevAutoSyncEnabled: false,
	})
	if err != nil {
		t.Fatal(err)
	}
	if disabled.ModelsDevAutoSyncEnabled {
		t.Fatal("ModelsDevAutoSyncEnabled = true, want persisted false")
	}
	if !IsRuntimeSettingKey(SettingModelsDevAutoSyncEnabled) {
		t.Fatal("models_dev_auto_sync_enabled is not a public runtime setting")
	}
	if _, err := ResolveGroupRuntimeSettings(
		defaults,
		config.Settings{SettingModelsDevAutoSyncEnabled: false},
	); err == nil {
		t.Fatal("Group override accepted system-only models_dev_auto_sync_enabled")
	}
}

func TestCompileRejectsRetiredRuntimeSetting(t *testing.T) {
	t.Parallel()
	const key = "retired_runtime_setting"
	if IsRuntimeSettingKey(key) {
		t.Fatal("retired runtime setting remains public")
	}
	if err := ValidateRuntimeSetting(key, json.Number("900")); err == nil {
		t.Fatal("ValidateRuntimeSetting accepted retired runtime setting")
	}
	if _, err := ResolveRuntimeSettings(config.Settings{key: json.Number("900")}); err == nil {
		t.Fatal("ResolveRuntimeSettings accepted retired runtime setting")
	}
}

func TestResolveBlacklistReleaseDefaultsAndSystemOverride(t *testing.T) {
	defaults, err := ResolveRuntimeSettings(nil)
	if err != nil {
		t.Fatal(err)
	}
	if defaults.BlacklistReleaseSeconds != 3600 {
		t.Fatalf("BlacklistReleaseSeconds = %d, want 3600", defaults.BlacklistReleaseSeconds)
	}
	overridden, err := ResolveRuntimeSettings(config.Settings{
		SettingBlacklistReleaseSeconds: json.Number("900"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if overridden.BlacklistReleaseSeconds != 900 {
		t.Fatalf("BlacklistReleaseSeconds = %d, want 900", overridden.BlacklistReleaseSeconds)
	}
	if _, err := ResolveGroupRuntimeSettings(
		defaults,
		config.Settings{SettingBlacklistReleaseSeconds: json.Number("900")},
	); err == nil {
		t.Fatal("Group override accepted system-only blacklist_release_seconds")
	}
}

func TestCompileRejectsInvalidGlobalSettingsWithoutGroups(t *testing.T) {
	for _, input := range []config.Settings{
		{"request_log_retention_days": json.Number("0")},
		{"request_log_retention_days": json.Number("366")},
		{"request_timeout": json.Number("1.5")},
		{"unknown_public_setting": true},
	} {
		if _, err := Compile(CompileInput{SystemSettings: input}); err == nil {
			t.Fatalf("Compile(%#v) error = nil", input)
		}
	}
}

func TestConnectTimeoutIsNotAPublicRuntimeSetting(t *testing.T) {
	if IsRuntimeSettingKey("connect_timeout") {
		t.Fatal("connect_timeout remains a public runtime setting")
	}
	if err := ValidateRuntimeSetting("connect_timeout", json.Number("15")); err == nil {
		t.Fatal("connect_timeout was accepted even though the SDK cannot enforce it")
	}
}

func TestCompileValidatesDisabledGroupSettings(t *testing.T) {
	_, err := Compile(CompileInput{ChannelRegistry: channeltest.NewRegistry(t), Groups: []GroupConfig{{ID: 1, ChannelID: channel.OpenAI, Params: json.RawMessage(`{}`),
		Settings: config.Settings{"request_log_retention_days": 30},
		Enabled:  false,
	}}})
	if err == nil || !strings.Contains(err.Error(), "unknown group setting") {
		t.Fatalf("Compile() error = %v", err)
	}
}

func TestResolveRuntimeSettingsRejectsPresentNullHeaderRules(t *testing.T) {
	_, err := ResolveRuntimeSettings(config.Settings{SettingHeaderRules: nil})
	if err == nil {
		t.Fatal("ResolveRuntimeSettings() accepted present null header_rules")
	}
}

func TestParseHeaderRulesRejectsUnsafeNames(t *testing.T) {
	names := []string{
		"Connection",
		"proxy-connection",
		"KEEP-ALIVE",
		"te",
		"Trailer",
		"transfer-encoding",
		"Upgrade",
		"cookie",
		"Cookie2",
		"Proxy-Authorization",
		"pRoXy-Custom",
	}
	for _, name := range names {
		for _, section := range []string{"set", "remove"} {
			values := []string{"ordinary"}
			if section == "set" {
				values = append(values, "Bearer ${API_KEY}")
			}
			for _, value := range values {
				setting := map[string]any{}
				if section == "set" {
					setting[section] = map[string]any{name: value}
				} else {
					setting[section] = []any{name}
				}
				if err := ValidateRuntimeSetting(SettingHeaderRules, setting); err == nil {
					t.Errorf("parseHeaderRules accepted unsafe %s %q", section, name)
				}
			}
		}
	}
}

func TestParseHeaderRulesRejectsReservedContentCodingNames(t *testing.T) {
	for _, section := range []string{"set", "remove"} {
		for _, name := range []string{
			"Accept-Encoding",
			"aCcEpT-eNcOdInG",
			"Content-Encoding",
			"cOnTeNt-EnCoDiNg",
		} {
			t.Run(section+"/"+name, func(t *testing.T) {
				value := map[string]any{}
				if section == "set" {
					value[section] = map[string]any{name: "gzip"}
				} else {
					value[section] = []any{name}
				}
				if err := ValidateRuntimeSetting(SettingHeaderRules, value); err == nil {
					t.Fatalf("parseHeaderRules accepted header_rules.%s reserved name %q", section, name)
				}
			})
		}
	}
}

func TestValidateRuntimeSettingRejectsDuplicateHeaderRuleIdentities(t *testing.T) {
	tests := []struct {
		name  string
		value map[string]any
	}{
		{
			name: "duplicate remove names ignore ASCII case",
			value: map[string]any{
				"remove": []any{"X-Trace-ID", "x-trace-id"},
			},
		},
		{
			name: "set and remove names share one identity",
			value: map[string]any{
				"set":    map[string]any{"X-Trace-ID": "trace"},
				"remove": []any{"x-trace-id"},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := ValidateRuntimeSetting(SettingHeaderRules, test.value); err == nil {
				t.Fatal("ValidateRuntimeSetting() accepted duplicate Header Rule identity")
			}
		})
	}
}

func TestParseHeaderRulesRejectsSDKOwnedCredentialHeaders(t *testing.T) {
	for _, name := range []string{
		"Authorization",
		"Api-Key",
		"x-api-key",
		"X-Goog-Api-Key",
	} {
		for _, value := range []string{"secret-canary", "Bearer ${API_KEY}"} {
			err := ValidateRuntimeSetting(SettingHeaderRules, map[string]any{
				"set": map[string]any{name: value},
			})
			if err == nil {
				t.Errorf("parseHeaderRules accepted SDK-owned credential header %q", name)
			}
		}
		if err := ValidateRuntimeSetting(SettingHeaderRules, map[string]any{
			"remove": []any{name},
		}); err == nil {
			t.Errorf("parseHeaderRules accepted removal of SDK-owned credential header %q", name)
		}
	}

	err := ValidateRuntimeSetting(SettingHeaderRules, map[string]any{
		"set": map[string]any{
			"Accept":        "application/json",
			"X-Custom":      "ordinary",
			"X-Custom-Auth": "Token ${API_KEY}",
		},
	})
	if err != nil {
		t.Errorf("parseHeaderRules rejected ordinary values: %v", err)
	}
}

func TestHeaderDefaultsValidationInheritanceAndConfiguredNames(t *testing.T) {
	settings, err := ResolveRuntimeSettings(config.Settings{SettingHeaderRules: map[string]any{
		"default": map[string]any{"user-agent": "Go-http-client/1.1"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if got := settings.HeaderRules.Default["User-Agent"]; got != "Go-http-client/1.1" {
		t.Fatalf("default = %q, want Go-http-client/1.1", got)
	}
	if got := settings.HeaderRules.ConfiguredNames(); got != nil {
		t.Fatalf("default-only ConfiguredNames = %v, want nil", got)
	}
	inherited, err := ResolveGroupRuntimeSettings(settings, nil)
	if err != nil {
		t.Fatal(err)
	}
	inherited.HeaderRules.Default["User-Agent"] = "changed"
	if settings.HeaderRules.Default["User-Agent"] != "Go-http-client/1.1" {
		t.Fatal("inherited header default map is shared with system settings")
	}
	overridden, err := ResolveGroupRuntimeSettings(settings, config.Settings{SettingHeaderRules: map[string]any{
		"set": map[string]any{"X-Group": "own"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(overridden.HeaderRules.Default) != 0 {
		t.Fatalf("group override inherited system defaults: %#v", overridden.HeaderRules.Default)
	}

	invalid := []map[string]any{
		{"default": "invalid"},
		{"default": map[string]any{"Authorization": "secret"}},
		{"default": map[string]any{"Connection": "close"}},
		{"default": map[string]any{"Accept-Encoding": "gzip"}},
		{"default": map[string]any{"X-Test": "bad\r\nvalue"}},
		{"default": map[string]any{"X-Test": 1}},
		{"default": map[string]any{"X-Test": "one", "x-test": "two"}},
		{"default": map[string]any{"X-Test": "one"}, "set": map[string]any{"x-test": "two"}},
		{"default": map[string]any{"X-Test": "one"}, "remove": []any{"x-test"}},
	}
	for _, rules := range invalid {
		if err := ValidateRuntimeSetting(SettingHeaderRules, rules); err == nil {
			t.Fatalf("accepted invalid rules: %#v", rules)
		}
	}
	if err := ValidateRuntimeSetting(SettingResponseHeaderRules, map[string]any{
		"default": map[string]any{"X-Test": "one"},
	}); err == nil {
		t.Fatal("response header rules accepted default")
	}
}

func TestResolveRuntimeSettingsAppliesSystemOverrides(t *testing.T) {
	got, err := ResolveRuntimeSettings(config.Settings{
		SettingFirstByteTimeout:        json.Number("180"),
		SettingRequestTimeout:          json.Number("900"),
		SettingStreamIdleTimeout:       json.Number("45"),
		SettingBlacklistReleaseSeconds: json.Number("900"),
		SettingHeaderRules: map[string]any{
			"set":    map[string]any{"x-test": "value"},
			"remove": []any{"x-old"},
		},
		SettingRequestLogRetentionDays: json.Number("30"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if got.FirstByteTimeout != 180*time.Second ||
		got.RequestTimeout != 900*time.Second ||
		got.StreamIdleTimeout != 45*time.Second ||
		got.BlacklistReleaseSeconds != 900 ||
		got.RequestLogRetentionDays != 30 {
		t.Fatalf("settings = %#v", got)
	}
	wantRules := HeaderRules{Set: map[string]string{"X-Test": "value"}, Remove: []string{"X-Old"}}
	if !reflect.DeepEqual(got.HeaderRules, wantRules) {
		t.Fatalf("HeaderRules = %#v, want %#v", got.HeaderRules, wantRules)
	}
}

func TestResolveGroupRuntimeSettingsUsesGroupPrecedence(t *testing.T) {
	system, err := ResolveRuntimeSettings(config.Settings{
		SettingRequestTimeout: json.Number("700"),
		SettingHeaderRules:    map[string]any{"set": map[string]any{"X-System": "system"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	resolved, err := ResolveGroupRuntimeSettings(system, config.Settings{
		SettingFirstByteTimeout: json.Number("180"),
		SettingHeaderRules:      map[string]any{"set": map[string]any{"X-Group": "group"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resolved.Timeouts.Request != 700*time.Second || resolved.Timeouts.FirstByte != 180*time.Second {
		t.Fatalf("timeouts = %#v", resolved.Timeouts)
	}
	wantRules := HeaderRules{Set: map[string]string{"X-Group": "group"}}
	if !reflect.DeepEqual(resolved.HeaderRules, wantRules) {
		t.Fatalf("rules = %#v, want replacement %#v", resolved.HeaderRules, wantRules)
	}
}

func TestResolveGroupRuntimeSettingsRejectsPresentNullHeaderRules(t *testing.T) {
	_, err := ResolveGroupRuntimeSettings(
		DefaultRuntimeSettings(),
		config.Settings{SettingHeaderRules: nil},
	)
	if err == nil {
		t.Fatal("ResolveGroupRuntimeSettings() accepted present null header_rules")
	}
}

func TestValidateRuntimeSettingBoundaries(t *testing.T) {
	for _, value := range []any{json.Number("1"), json.Number("365")} {
		if err := ValidateRuntimeSetting(SettingRequestLogRetentionDays, value); err != nil {
			t.Fatalf("valid retention %v: %v", value, err)
		}
	}
	for _, value := range []any{json.Number("0"), json.Number("366"), json.Number("1.5"), "7"} {
		if err := ValidateRuntimeSetting(SettingRequestLogRetentionDays, value); err == nil {
			t.Fatalf("invalid retention %v accepted", value)
		}
	}
}

func TestValidateRuntimeSettingAcceptsSupportedWholeNumberTypes(t *testing.T) {
	for _, value := range []any{1, int64(365), float64(30), json.Number("3e1")} {
		if err := ValidateRuntimeSetting(SettingRequestLogRetentionDays, value); err != nil {
			t.Fatalf("valid retention %#v: %v", value, err)
		}
	}
}

func TestIsRuntimeSettingKeyRecognizesOnlyPublicRuntimeKeys(t *testing.T) {
	for _, key := range []string{
		SettingFirstByteTimeout,
		SettingRequestTimeout,
		SettingStreamIdleTimeout,
		SettingHeaderRules,
		SettingCORS,
		SettingResponseHeaderRules,
		SettingRetryCount,
		SettingBlacklistThreshold,
		SettingBlacklistReleaseSeconds,
		SettingAffinityEnabled,
		SettingAffinityTTL,
		SettingAffinityCapacity,
		SettingRequestLogRetentionDays,
	} {
		if !IsRuntimeSettingKey(key) {
			t.Errorf("IsRuntimeSettingKey(%q) = false", key)
		}
	}
	// buffered_stream is no longer a valid runtime setting key (U003).
	if IsRuntimeSettingKey("buffered_stream") {
		t.Error("IsRuntimeSettingKey(buffered_stream) = true, want false: key retired in U003")
	}
	for _, key := range []string{"", "retry_enabled", "blacklist_enabled", "_internal.bootstrap"} {
		if IsRuntimeSettingKey(key) {
			t.Errorf("IsRuntimeSettingKey(%q) = true", key)
		}
	}
}

func TestBufferedStreamIsNoLongerAValidSettingKey(t *testing.T) {
	// U003: buffered_stream is retired. ResolveRuntimeSettings and
	// ResolveGroupRuntimeSettings must reject it as an unknown key.
	if _, err := ResolveRuntimeSettings(config.Settings{"buffered_stream": true}); err == nil {
		t.Error("ResolveRuntimeSettings(buffered_stream) accepted retired key")
	}
	if _, err := ResolveGroupRuntimeSettings(DefaultRuntimeSettings(), config.Settings{"buffered_stream": true}); err == nil {
		t.Error("ResolveGroupRuntimeSettings(buffered_stream) accepted retired key")
	}
	if err := ValidateRuntimeSetting("buffered_stream", true); err == nil {
		t.Error("ValidateRuntimeSetting(buffered_stream) accepted retired key")
	}
}

func TestRuntimeSettingsOwnHeaderRuleCopies(t *testing.T) {
	set := map[string]any{"X-Test": "original"}
	remove := []any{"X-Old"}
	got, err := ResolveRuntimeSettings(config.Settings{
		SettingHeaderRules: map[string]any{"set": set, "remove": remove},
	})
	if err != nil {
		t.Fatal(err)
	}
	set["X-Test"] = "mutated"
	remove[0] = "X-Mutated"
	if got.HeaderRules.Set["X-Test"] != "original" || got.HeaderRules.Remove[0] != "X-Old" {
		t.Fatalf("HeaderRules changed with input: %#v", got.HeaderRules)
	}
}

func TestResolveGroupRuntimeSettingsOwnsSystemHeaderRuleCopy(t *testing.T) {
	system, err := ResolveRuntimeSettings(config.Settings{
		SettingHeaderRules: map[string]any{
			"set":    map[string]any{"X-System": "system"},
			"remove": []any{"X-Old"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	resolved, err := ResolveGroupRuntimeSettings(system, nil)
	if err != nil {
		t.Fatal(err)
	}
	system.HeaderRules.Set["X-System"] = "mutated"
	system.HeaderRules.Remove[0] = "X-Mutated"
	if resolved.HeaderRules.Set["X-System"] != "system" || resolved.HeaderRules.Remove[0] != "X-Old" {
		t.Fatalf("group rules changed with system settings: %#v", resolved.HeaderRules)
	}
}

func TestResolvedGroupSettingsOwnsHeaderRuleCopies(t *testing.T) {
	base, err := ResolveRuntimeSettings(config.Settings{
		SettingHeaderRules: map[string]any{"set": map[string]any{"X-System": "system"}, "remove": []any{"X-Old"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	first, err := ResolveGroupRuntimeSettings(base, nil)
	if err != nil {
		t.Fatal(err)
	}
	first.HeaderRules.Set["X-System"] = "changed"
	first.HeaderRules.Remove[0] = "X-Changed"
	second, err := ResolveGroupRuntimeSettings(base, nil)
	if err != nil {
		t.Fatal(err)
	}
	if base.HeaderRules.Set["X-System"] != "system" || base.HeaderRules.Remove[0] != "X-Old" ||
		second.HeaderRules.Set["X-System"] != "system" || second.HeaderRules.Remove[0] != "X-Old" {
		t.Fatalf("header rules aliased: base=%#v second=%#v", base.HeaderRules, second.HeaderRules)
	}
}

func TestBlacklistReleaseSecondsDefaultsAndResolvesPositively(t *testing.T) {
	if got := DefaultRuntimeSettings().BlacklistReleaseSeconds; got != 3600 {
		t.Fatalf("default BlacklistReleaseSeconds = %d, want 3600", got)
	}
	resolved, err := ResolveRuntimeSettings(config.Settings{
		SettingBlacklistReleaseSeconds: json.Number("900"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if resolved.BlacklistReleaseSeconds != 900 {
		t.Fatalf("BlacklistReleaseSeconds = %d, want 900", resolved.BlacklistReleaseSeconds)
	}
	if !IsRuntimeSettingKey(SettingBlacklistReleaseSeconds) {
		t.Fatalf("IsRuntimeSettingKey(%q) = false", SettingBlacklistReleaseSeconds)
	}
	for _, invalid := range []any{json.Number("0"), json.Number("-1"), "3600", 1.5} {
		if err := ValidateRuntimeSetting(SettingBlacklistReleaseSeconds, invalid); err == nil {
			t.Errorf("ValidateRuntimeSetting(%v) accepted invalid value", invalid)
		}
		if _, err := ResolveRuntimeSettings(config.Settings{
			SettingBlacklistReleaseSeconds: invalid,
		}); err == nil {
			t.Errorf("ResolveRuntimeSettings(%v) accepted invalid value", invalid)
		}
	}
	// blacklist_release_seconds stays a system-level policy; group settings must
	// not override it.
	if _, err := ResolveGroupRuntimeSettings(
		DefaultRuntimeSettings(),
		config.Settings{SettingBlacklistReleaseSeconds: json.Number("60")},
	); err == nil {
		t.Fatal("ResolveGroupRuntimeSettings accepted system-only blacklist_release_seconds")
	}
}

func TestResilienceRuntimeSettings(t *testing.T) {
	for _, tc := range []struct {
		key            string
		valid, invalid []any
	}{
		{"failover_timeout_seconds", []any{1, 3601}, []any{0, -1, 1.5}},
		{"recovery_duration_seconds", []any{1, 3601}, []any{0, -1, 1.5}},
		{"retry_budget_percent", []any{0, 100}, []any{-1, 101, 1.5}},
	} {
		if !IsRuntimeSettingKey(tc.key) {
			t.Errorf("%s not registered", tc.key)
		}
		for _, value := range tc.valid {
			if err := ValidateRuntimeSetting(tc.key, value); err != nil {
				t.Errorf("%s=%v: %v", tc.key, value, err)
			}
			if _, err := ResolveRuntimeSettings(config.Settings{tc.key: value}); err != nil {
				t.Errorf("resolve %s=%v: %v", tc.key, value, err)
			}
			if _, err := ResolveGroupRuntimeSettings(DefaultRuntimeSettings(), config.Settings{tc.key: value}); err == nil {
				t.Errorf("group accepted %s", tc.key)
			}
		}
		for _, value := range tc.invalid {
			if err := ValidateRuntimeSetting(tc.key, value); err == nil {
				t.Errorf("accepted %s=%v", tc.key, value)
			}
			if _, err := ResolveRuntimeSettings(config.Settings{tc.key: value}); err == nil {
				t.Errorf("resolved invalid %s=%v", tc.key, value)
			}
		}
	}
}
