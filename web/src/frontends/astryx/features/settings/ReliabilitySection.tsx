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

type NumericSettingKey =
  | 'blacklist_release_seconds'
  | 'failover_timeout_seconds'
  | 'recovery_duration_seconds'
  | 'retry_budget_percent'

type NumericRowConfig = {
  key: NumericSettingKey
  helpKey: Parameters<ReturnType<typeof useT>>[0]
  effectiveKey: 'effectiveValue' | 'effectivePercent'
  unitKey: 'seconds' | 'percentUnit'
  min?: string
  max?: string
  divided?: boolean
}

const numericRows: NumericRowConfig[] = [
  {
    key: 'blacklist_release_seconds',
    helpKey: 'settings.runtime.blacklistReleaseHelp',
    effectiveKey: 'effectiveValue',
    unitKey: 'seconds',
    divided: false,
  },
  {
    key: 'failover_timeout_seconds',
    helpKey: 'settings.runtime.failover_timeout_secondsHelp',
    effectiveKey: 'effectiveValue',
    unitKey: 'seconds',
    min: '1',
  },
  {
    key: 'recovery_duration_seconds',
    helpKey: 'settings.runtime.recovery_duration_secondsHelp',
    effectiveKey: 'effectiveValue',
    unitKey: 'seconds',
    min: '1',
  },
  {
    key: 'retry_budget_percent',
    helpKey: 'settings.runtime.retry_budget_percentHelp',
    effectiveKey: 'effectivePercent',
    unitKey: 'percentUnit',
    min: '0',
    max: '100',
    divided: false,
  },
]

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
  const numericError = (key: NumericSettingKey): string | undefined => {
    if (!tools.hasOverride(key)) return undefined
    if (key === 'retry_budget_percent')
      return isValidPercent(draft.values[key]) ? undefined : t('settings.runtime.percentError')
    return isValidTimeout(draft.values[key]) ? undefined : t('settings.runtime.timeoutError')
  }
  const numericRow = ({
    key,
    helpKey,
    effectiveKey,
    unitKey,
    min,
    max,
    divided = true,
  }: NumericRowConfig) => (
    <SettingRow
      key={key}
      label={t(`settings.runtime.${key}`)}
      value={
        tools.isPendingRestore(key)
          ? t('settings.runtime.resetPending')
          : tools.hasOverride(key)
            ? t(`settings.runtime.${effectiveKey}`, { value: draft.values[key] })
            : t(`settings.runtime.${effectiveKey}`, {
                value: formatInteger(base.settings.values[key], locale),
              })
      }
      help={t(helpKey)}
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
          error={numericError(key)}
          unit={t(`settings.runtime.${unitKey}`)}
          min={min}
          max={max}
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

      {numericRows.map(numericRow)}
    </SettingsSectionFrame>
  )
}
