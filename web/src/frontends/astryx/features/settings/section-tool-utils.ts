import { useT } from '../../app/i18n'
import {
  cloneSettingsDraft,
  setSettingsOverride,
  type SettingsDraft,
} from '@shared/domain/settings/settings-patch'
import type { RuntimeSettingKey, SettingsResource } from '@shared/control/resources/settings'

export interface SettingsSectionProps {
  base: SettingsResource
  draft: SettingsDraft
  /** Classic `disabled` — true while a save/restore operation owns the draft. */
  disabled: boolean
  publish: (key: RuntimeSettingKey, draft: SettingsDraft) => void
}

/**
 * Per-section row helpers. Classic duplicated this exact block in all six
 * sections; React sections share it via one hook.
 */
export function useSettingTools({ base, draft, publish }: SettingsSectionProps) {
  const t = useT()
  return {
    hasOverride: (key: RuntimeSettingKey) => draft.overrides.has(key),
    isPendingRestore: (key: RuntimeSettingKey) =>
      !draft.overrides.has(key) && base.settings.overrides.includes(key),
    toggleOverride: (key: RuntimeSettingKey) => {
      publish(key, setSettingsOverride(base.settings, draft, key, !draft.overrides.has(key)))
    },
    /** Clone the draft, mutate it, publish. */
    update: (key: RuntimeSettingKey, mutate: (next: SettingsDraft) => void) => {
      const next = cloneSettingsDraft(draft)
      mutate(next)
      publish(key, next)
    },
    /** `'12'` → `12`, `''`/garbage → `NaN` (classic's invalid-intermediate state). */
    parseCount: (value: string) => (value.trim() === '' ? Number.NaN : Number(value)),
    sourceLabel: (key: RuntimeSettingKey) => {
      if (draft.overrides.has(key)) return t('settings.runtime.overrideSource')
      if (base.settings.overrides.includes(key)) return t('settings.runtime.pendingRestoreSource')
      return t('settings.runtime.defaultSource')
    },
    actionLabel: (key: RuntimeSettingKey) =>
      draft.overrides.has(key)
        ? t('settings.runtime.restoreDefault')
        : t('settings.runtime.override'),
  }
}

/**
 * Draft number → input text. `NaN` renders as the empty string, matching what
 * a number input shows for `String(NaN)` in classic.
 */
export function numberText(value: number): string {
  return Number.isNaN(value) ? '' : String(value)
}
