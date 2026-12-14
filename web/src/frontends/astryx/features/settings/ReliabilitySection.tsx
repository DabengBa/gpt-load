import { useIntl } from 'react-intl'

import { SettingRow } from '../../components/setting-chrome'
import { useT } from '../../app/i18n'
import { formatInteger } from '@shared/lib/format'
import {
  isValidNonNegativeInteger,
  isValidPercent,
  isValidPositiveCount,
  isValidTimeout,
} from '@shared/domain/settings/settings-patch'
import type { PolicyCountSettingKey } from '@shared/control/resources/settings'
import { numberText, useSettingTools, type SettingsSectionProps } from './section-tool-utils'
import { SettingsSectionFrame } from './section-tools'
import { SettingNumberInput } from './SettingNumberInput'

const policyRows = [
  { key: 'retry_count', helpKey: 'retryCountHelp' },
  { key: 'first_provider_attempts', helpKey: 'firstProviderAttemptsHelp' },
  { key: 'blacklist_threshold', helpKey: 'blacklistThresholdHelp' },
] as const

export function ReliabilitySection(props: SettingsSectionProps) {
  const { base, draft, disabled } = props
  const t = useT()
  const tools = useSettingTools(props)
  const { locale } = useIntl()

  const policyValue = (key: PolicyCountSettingKey): string => {
    if (tools.isPendingRestore(key)) return t('settings.runtime.resetPending')
    if (tools.hasOverride(key))
      return t('settings.runtime.effectiveCount', { value: draft.values[key] })
    return t('settings.runtime.effectiveCount', {
      value: formatInteger(base.settings.values[key], locale),
    })
  }
  const policyCountError = (key: PolicyCountSettingKey): string | undefined =>
    tools.hasOverride(key) &&
    !(key === 'first_provider_attempts'
      ? isValidPositiveCount(draft.values[key])
      : isValidNonNegativeInteger(draft.values[key]))
      ? key === 'first_provider_attempts'
        ? t('settings.runtime.positiveCountError')
        : t('settings.runtime.nonNegativeIntegerError')
      : undefined
  const blacklistReleaseError = (): string | undefined =>
    tools.hasOverride('blacklist_release_seconds') &&
    !isValidTimeout(draft.values.blacklist_release_seconds)
      ? t('settings.runtime.timeoutError')
      : undefined
  const percentError = (key: 'retry_budget_percent'): string | undefined =>
    tools.hasOverride(key) && !isValidPercent(draft.values[key])
      ? t('settings.runtime.percentError')
      : undefined
  const secondsError = (
    key: 'failover_timeout_seconds' | 'recovery_duration_seconds',
  ): string | undefined =>
    tools.hasOverride(key) && !isValidTimeout(draft.values[key])
      ? t('settings.runtime.timeoutError')
      : undefined
  const secondsRow = (
    key: 'failover_timeout_seconds' | 'recovery_duration_seconds',
    divided = true,
  ) => (
    <SettingRow
      label={t(`settings.runtime.${key}`)}
      value={
        tools.isPendingRestore(key)
          ? t('settings.runtime.resetPending')
          : tools.hasOverride(key)
            ? t('settings.runtime.effectiveValue', { value: draft.values[key] })
            : t('settings.runtime.effectiveValue', {
                value: formatInteger(base.settings.values[key], locale),
              })
      }
      help={t(`settings.runtime.${key}Help`)}
      sourceLabel={tools.sourceLabel(key)}
      actionLabel={tools.actionLabel(key)}
      overridden={tools.hasOverride(key)}
      pendingRestore={tools.isPendingRestore(key)}
      divided={divided}
      disabled={disabled}
      onToggle={() => tools.toggleOverride(key)}
      control={
        <SettingNumberInput
          id={`settings-value-${key}`}
          value={numberText(draft.values[key])}
          label={t('settings.runtime.valueFor', { field: t(`settings.runtime.${key}`) })}
          error={secondsError(key)}
          unit={t('settings.runtime.seconds')}
          min="1"
          disabled={disabled}
          onChange={(value) =>
            tools.update(key, (next) => {
              next.values[key] = tools.parseCount(value)
            })
          }
        />
      }
    />
  )

  return (
    <SettingsSectionFrame
      id="settings-reliability"
      title={t('settings.reliability.title')}
      description={t('settings.reliability.description')}
    >
      {policyRows.map((policy) => (
        <SettingRow
          key={policy.key}
          label={t(`settings.runtime.${policy.key}`)}
          value={policyValue(policy.key)}
          help={t(`settings.runtime.${policy.helpKey}`)}
          sourceLabel={tools.sourceLabel(policy.key)}
          actionLabel={tools.actionLabel(policy.key)}
          overridden={tools.hasOverride(policy.key)}
          pendingRestore={tools.isPendingRestore(policy.key)}
          disabled={disabled}
          onToggle={() => tools.toggleOverride(policy.key)}
          control={
            <SettingNumberInput
              id={`settings-value-${policy.key}`}
              value={numberText(draft.values[policy.key])}
              label={t('settings.runtime.valueFor', {
                field: t(`settings.runtime.${policy.key}`),
              })}
              error={policyCountError(policy.key)}
              unit={t('settings.runtime.countUnit')}
              min={policy.key === 'first_provider_attempts' ? '1' : '0'}
              disabled={disabled}
              onChange={(value) =>
                tools.update(policy.key, (next) => {
                  next.values[policy.key] = tools.parseCount(value)
                })
              }
            />
          }
        />
      ))}

      <SettingRow
        label={t('settings.runtime.blacklist_release_seconds')}
        value={
          tools.isPendingRestore('blacklist_release_seconds')
            ? t('settings.runtime.resetPending')
            : tools.hasOverride('blacklist_release_seconds')
              ? t('settings.runtime.effectiveValue', {
                  value: draft.values.blacklist_release_seconds,
                })
              : t('settings.runtime.effectiveValue', {
                  value: formatInteger(base.settings.values.blacklist_release_seconds, locale),
                })
        }
        help={t('settings.runtime.blacklistReleaseHelp')}
        sourceLabel={tools.sourceLabel('blacklist_release_seconds')}
        actionLabel={tools.actionLabel('blacklist_release_seconds')}
        overridden={tools.hasOverride('blacklist_release_seconds')}
        pendingRestore={tools.isPendingRestore('blacklist_release_seconds')}
        divided={false}
        disabled={disabled}
        onToggle={() => tools.toggleOverride('blacklist_release_seconds')}
        control={
          <SettingNumberInput
            id="settings-value-blacklist_release_seconds"
            value={numberText(draft.values.blacklist_release_seconds)}
            label={t('settings.runtime.valueFor', {
              field: t('settings.runtime.blacklist_release_seconds'),
            })}
            error={blacklistReleaseError()}
            unit={t('settings.runtime.seconds')}
            disabled={disabled}
            onChange={(value) =>
              tools.update('blacklist_release_seconds', (next) => {
                next.values.blacklist_release_seconds = tools.parseCount(value)
              })
            }
          />
        }
      />
      {secondsRow('failover_timeout_seconds')}
      {secondsRow('recovery_duration_seconds')}
      <SettingRow
        label={t('settings.runtime.retry_budget_percent')}
        value={
          tools.isPendingRestore('retry_budget_percent')
            ? t('settings.runtime.resetPending')
            : tools.hasOverride('retry_budget_percent')
              ? t('settings.runtime.effectivePercent', { value: draft.values.retry_budget_percent })
              : t('settings.runtime.effectivePercent', {
                  value: formatInteger(base.settings.values.retry_budget_percent, locale),
                })
        }
        help={t('settings.runtime.retry_budget_percentHelp')}
        sourceLabel={tools.sourceLabel('retry_budget_percent')}
        actionLabel={tools.actionLabel('retry_budget_percent')}
        overridden={tools.hasOverride('retry_budget_percent')}
        pendingRestore={tools.isPendingRestore('retry_budget_percent')}
        divided={false}
        disabled={disabled}
        onToggle={() => tools.toggleOverride('retry_budget_percent')}
        control={
          <SettingNumberInput
            id="settings-value-retry_budget_percent"
            value={numberText(draft.values.retry_budget_percent)}
            label={t('settings.runtime.valueFor', {
              field: t('settings.runtime.retry_budget_percent'),
            })}
            error={percentError('retry_budget_percent')}
            unit={t('settings.runtime.percentUnit')}
            min="0"
            max="100"
            disabled={disabled}
            onChange={(value) =>
              tools.update('retry_budget_percent', (next) => {
                next.values.retry_budget_percent = tools.parseCount(value)
              })
            }
          />
        }
      />
    </SettingsSectionFrame>
  )
}
