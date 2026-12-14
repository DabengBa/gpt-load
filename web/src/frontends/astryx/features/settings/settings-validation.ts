import {
  runtimeSettingKeys,
  type RuntimeSettingKey,
  type SettingsPatch,
} from '@shared/control/resources/settings'
import {
  isValidAffinityCapacity,
  isValidNonNegativeInteger,
  isValidPercent,
  isValidPositiveCount,
  isValidRetention,
  isValidTimeout,
  type SettingsDraft,
} from '@shared/domain/settings/settings-patch'
import type { SettingsRouteSection } from '@shared/routing/settings-route'
import { sectionID } from './use-settings-navigation'

const timeoutKeys = [
  'first_byte_timeout',
  'request_timeout',
  'stream_idle_timeout',
  'blacklist_release_seconds',
  'failover_timeout_seconds',
  'recovery_duration_seconds',
  'affinity_ttl',
] as const

const browserAccessKeys: ReadonlySet<RuntimeSettingKey> = new Set([
  'header_rules',
  'cors',
  'response_header_rules',
])

export interface SettingsValidity {
  browserAccess: boolean
  headerRules: boolean
  cors: boolean
  responseHeaderRules: boolean
}

type Translate = ReturnType<typeof import('../../app/i18n').useT>

export function settingLabel(key: RuntimeSettingKey, t: Translate): string {
  if (key === 'affinity_enabled' || key === 'affinity_ttl' || key === 'affinity_capacity')
    return t(`settings.affinity.${key}`)
  if (key === 'request_log_retention_days') return t('settings.logs.retention')
  if (key === 'header_rules') return t('settings.headers.blockTitle')
  if (key === 'cors') return t('settings.browserAccess.cors.title')
  if (key === 'response_header_rules') return t('settings.browserAccess.responseHeaders.title')
  return t(`settings.runtime.${key}`)
}

export function collectChangedSettingKeys(
  patch: SettingsPatch,
  headerRulesInvalidEdits: boolean,
  responseRulesInvalidEdits: boolean,
): RuntimeSettingKey[] {
  const changed = runtimeSettingKeys.filter((key) =>
    Object.prototype.hasOwnProperty.call(patch, key),
  ) as RuntimeSettingKey[]
  if (headerRulesInvalidEdits && !changed.includes('header_rules')) changed.push('header_rules')
  if (responseRulesInvalidEdits && !changed.includes('response_header_rules'))
    changed.push('response_header_rules')
  return changed
}

export function collectInvalidSettingsKeys(
  draft: SettingsDraft | null,
  validity: SettingsValidity,
): RuntimeSettingKey[] {
  if (draft === null) return []
  return runtimeSettingKeys.filter((key) => {
    if (!draft.overrides.has(key)) return false
    if (key === 'stream_total_timeout')
      return !isValidNonNegativeInteger(draft.values[key]) || draft.values[key] > 9_223_372_036
    if ((timeoutKeys as readonly string[]).includes(key))
      return !isValidTimeout(draft.values[key as (typeof timeoutKeys)[number]])
    if (key === 'header_rules') return !validity.headerRules
    if (key === 'cors') return !validity.cors
    if (key === 'response_header_rules') return !validity.responseHeaderRules
    if (key === 'request_log_retention_days')
      return !isValidRetention(draft.values.request_log_retention_days)
    if (key === 'affinity_capacity') return !isValidAffinityCapacity(draft.values.affinity_capacity)
    if (key === 'retry_budget_percent') return !isValidPercent(draft.values.retry_budget_percent)
    if (key === 'first_provider_attempts') return !isValidPositiveCount(draft.values[key])
    if (key === 'retry_count' || key === 'blacklist_threshold')
      return !isValidNonNegativeInteger(draft.values[key])
    return false
  })
}

function settingTarget(key: RuntimeSettingKey): string {
  return browserAccessKeys.has(key) ? 'settings-browser-access' : `settings-value-${key}`
}

function sectionForKey(key: RuntimeSettingKey): SettingsRouteSection {
  if (browserAccessKeys.has(key)) return 'browser-access'
  if (
    key === 'route_strategy' ||
    key === 'affinity_enabled' ||
    key === 'affinity_ttl' ||
    key === 'affinity_capacity'
  )
    return 'routing'
  if (
    key === 'first_byte_timeout' ||
    key === 'request_timeout' ||
    key === 'stream_total_timeout' ||
    key === 'stream_idle_timeout' ||
    key === 'responses_websocket_enabled'
  )
    return 'connection'
  if (
    key === 'retry_count' ||
    key === 'first_provider_attempts' ||
    key === 'blacklist_threshold' ||
    key === 'blacklist_release_seconds' ||
    key === 'failover_timeout_seconds' ||
    key === 'retry_budget_percent' ||
    key === 'recovery_duration_seconds'
  )
    return 'reliability'
  return 'data-maintenance'
}

export function focusInvalidSetting(
  key: RuntimeSettingKey,
  navigateSection: (id: string) => void,
): void {
  const id = settingTarget(key)
  const sectionElementId = sectionID(sectionForKey(key))
  navigateSection(sectionElementId)
  requestAnimationFrame(() => {
    const target = browserAccessKeys.has(key)
      ? (document
          .getElementById(sectionElementId)
          ?.querySelector<HTMLElement>('[aria-invalid="true"]') ??
        document.getElementById(sectionElementId))
      : document.getElementById(id)
    target?.focus()
  })
}
