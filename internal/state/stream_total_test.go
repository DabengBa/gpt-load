package state

import (
	"encoding/json"
	"gpt-load/internal/platform/config"
	"testing"
	"time"
)

func TestStreamTotalInheritance(t *testing.T) {
	for _, tc := range []struct {
		system, group config.Settings
		want          time.Duration
	}{
		{config.Settings{"request_timeout": 40}, config.Settings{"request_timeout": 20}, 20 * time.Second},
		{config.Settings{"stream_total_timeout": 0}, config.Settings{"request_timeout": 20}, 0},
		{config.Settings{"stream_total_timeout": 30}, config.Settings{"stream_total_timeout": 0}, 0},
		{nil, config.Settings{"stream_total_timeout": 15}, 15 * time.Second},
	} {
		base, err := ResolveRuntimeSettings(tc.system)
		if err != nil {
			t.Fatal(err)
		}
		got, err := ResolveGroupRuntimeSettings(base, tc.group)
		if err != nil {
			t.Fatal(err)
		}
		if got.Timeouts.StreamTotal != tc.want {
			t.Errorf("got %v want %v", got.Timeouts.StreamTotal, tc.want)
		}
	}
}

func TestStreamTotalValidation(t *testing.T) {
	for _, value := range []any{0, 1, json.Number("9223372036")} {
		if err := ValidateRuntimeSetting(SettingStreamTotalTimeout, value); err != nil {
			t.Errorf("%v: %v", value, err)
		}
	}
	for _, value := range []any{-1, 1.5, json.Number("9223372037"), nil, "0"} {
		if err := ValidateRuntimeSetting(SettingStreamTotalTimeout, value); err == nil {
			t.Errorf("accepted %v", value)
		}
	}
}
