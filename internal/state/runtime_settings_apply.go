package state

import "gpt-load/internal/platform/config"

func ResolveRuntimeSettings(settings config.Settings) (RuntimeSettings, error) {
	resolved := DefaultRuntimeSettings()
	for key, value := range settings {
		handled, err := applyRuntimeSettingsFirst(&resolved, key, value)
		if handled {
			if err != nil {
				return RuntimeSettings{}, err
			}
			continue
		}
		if handled, err := applyRuntimeSettingsSecond(&resolved, key, value); handled {
			if err != nil {
				return RuntimeSettings{}, err
			}
			continue
		}
		if err := applyRuntimeSettingsThird(&resolved, key, value); err != nil {
			return RuntimeSettings{}, err
		}
	}
	return resolved, nil
}
