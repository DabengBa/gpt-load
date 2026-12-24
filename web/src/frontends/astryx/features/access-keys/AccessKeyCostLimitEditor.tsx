import {
  Code,
  Divider,
  Heading,
  Icon,
  IconButton,
  Selector,
  Stack,
  StackItem,
  Switch,
  Text,
  TextInput,
  Toolbar,
} from '@astryxdesign/core'
import { ProgressBar } from '@astryxdesign/core/ProgressBar'
import { Plus, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { useIntl } from 'react-intl'

import type {
  AccessKeyCostLimitRuleStatusDto,
  AccessKeyCostLimitStatusDto,
} from '@shared/control/types'
import type { AccessKeyCostLimitRuleDraft } from '@shared/domain/access-keys/access-key-patch'
import type { MessageId } from '@shared/i18n/message-ids'
import { quotaProgressTone } from '@shared/lib/quota-progress'
import { formatUSD } from '@shared/lib/format'
import { createUUID } from '@shared/lib/uuid'

import { useT } from '../../app/i18n'
import { CostLimitWindowTime } from './CostLimitWindowTime'
import { monoInputStyle } from '../../components/mono-input-style'

const quotaProgressVariants = {
  success: 'success',
  warning: 'warning',
  danger: 'error',
} as const

function AmountCell({
  rule,
  label,
  disabled,
  showLabel,
  onChange,
}: {
  rule: AccessKeyCostLimitRuleDraft
  label: string
  disabled: boolean
  showLabel?: boolean
  onChange: (next: string) => void
}) {
  return (
    <TextInput
      id={`cost-limit-amount-${rule.clientKey}`}
      label={label}
      isLabelHidden={!showLabel}
      size="sm"
      width="100%"
      value={rule.limit_usd}
      isDisabled={disabled}
      startIcon={
        <Text as="span" type="inherit" aria-hidden="true">
          $
        </Text>
      }
      controlStyle={monoInputStyle}
      inputMode="decimal"
      hasAutoCorrect={false}
      hasSpellCheck={false}
      onChange={onChange}
    />
  )
}

type PeriodUnit = 'seconds' | 'minutes' | 'hours' | 'days'

const periodUnits: ReadonlyArray<{ value: PeriodUnit; seconds: number }> = [
  { value: 'seconds', seconds: 1 },
  { value: 'minutes', seconds: 60 },
  { value: 'hours', seconds: 3_600 },
  { value: 'days', seconds: 86_400 },
]

function periodUnit(seconds: number | undefined): PeriodUnit {
  const value = seconds ?? 0
  for (const unit of [...periodUnits].reverse()) {
    if (value > 0 && value % unit.seconds === 0) return unit.value
  }
  return 'seconds'
}

function unitSeconds(unit: PeriodUnit): number {
  return periodUnits.find((candidate) => candidate.value === unit)?.seconds ?? 1
}

function periodValue(seconds: number | undefined): number {
  const unit = periodUnit(seconds)
  return Math.max(1, Math.floor((seconds ?? 0) / unitSeconds(unit)))
}

function remainingPercent(runtime: AccessKeyCostLimitRuleStatusDto): number {
  if (runtime.status === 'inactive') return 100
  const limit = Number(runtime.limit_usd)
  const remaining = Number(runtime.remaining_usd)
  if (!Number.isFinite(limit) || !Number.isFinite(remaining) || limit <= 0) return 0
  return Math.round(Math.max(0, Math.min(100, (remaining / limit) * 100)))
}

function RuleRuntime({
  runtime,
  label,
  tail,
}: {
  runtime: AccessKeyCostLimitRuleStatusDto
  label: string
  tail?: ReactNode
}) {
  const t = useT()
  const intl = useIntl()
  const percent = remainingPercent(runtime)
  const tone = quotaProgressTone(percent, runtime.status === 'exhausted')
  const valueText = t('accessKeys.costLimits.remainingPercent', {
    value: intl.formatNumber(percent),
  })
  return (
    <Stack gap={1}>
      <Stack direction="horizontal" align="center" gap={2} data-quota-tone={tone}>
        <StackItem size="fill">
          <ProgressBar
            value={percent}
            variant={quotaProgressVariants[tone]}
            label={label}
            formatValueLabel={() => valueText}
            isLabelHidden
          />
        </StackItem>
        <Code color="secondary">{valueText}</Code>
        {tail !== undefined && (
          <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
            {tail}
          </Text>
        )}
      </Stack>
      <Text as="p" type="supporting" color="secondary">
        {t('accessKeys.costLimits.amounts', {
          used: formatUSD(runtime.used_usd, intl.locale),
          reserved: formatUSD(runtime.reserved_usd, intl.locale),
          remaining: formatUSD(runtime.remaining_usd, intl.locale),
        })}
      </Text>
    </Stack>
  )
}

export function AccessKeyCostLimitEditor({
  value,
  runtimeStatus,
  disabled,
  onChange,
}: {
  value: AccessKeyCostLimitRuleDraft[]
  runtimeStatus: AccessKeyCostLimitStatusDto | null
  disabled: boolean
  onChange: (value: AccessKeyCostLimitRuleDraft[]) => void
}) {
  const t = useT()

  const totalRules = value.filter((rule) => rule.kind === 'total')
  const periodicRules = value.filter((rule) => rule.kind === 'periodic')
  const totalCount = totalRules.length
  const periodicCount = periodicRules.length
  const runtimeByID = new Map((runtimeStatus?.rules ?? []).map((rule) => [rule.id, rule]))
  const runtimeFor = (rule: AccessKeyCostLimitRuleDraft) =>
    rule.id === undefined ? undefined : runtimeByID.get(rule.id)

  const periodUnitOptions = periodUnits.map((unit) => ({
    value: unit.value,
    label: t(`accessKeys.drawer.costLimits.units.${unit.value}` as MessageId),
  }))

  const updateRule = (clientKey: string, patch: Partial<AccessKeyCostLimitRuleDraft>): void => {
    onChange(value.map((rule) => (rule.clientKey === clientKey ? { ...rule, ...patch } : rule)))
  }

  const removeRule = (clientKey: string): void => {
    onChange(value.filter((rule) => rule.clientKey !== clientKey))
  }

  const removeRules = (kind: 'total' | 'periodic'): void => {
    onChange(value.filter((rule) => rule.kind !== kind))
  }

  const addRule = (kind: 'total' | 'periodic'): void => {
    if (disabled || (kind === 'total' ? totalCount >= 1 : periodicCount >= 10)) return
    onChange([
      ...value,
      {
        clientKey: createUUID(),
        kind,
        limit_usd: kind === 'total' ? '100' : '20',
        ...(kind === 'periodic' ? { period_seconds: 18_000 } : {}),
      },
    ])
  }

  const setKindEnabled = (kind: 'total' | 'periodic', enabled: boolean): void => {
    if (disabled) return
    if (enabled) {
      if ((kind === 'total' ? totalCount : periodicCount) === 0) addRule(kind)
      return
    }
    removeRules(kind)
  }

  const updatePeriodValue = (rule: AccessKeyCostLimitRuleDraft, raw: string): void => {
    const parsed = Number(raw)
    updateRule(rule.clientKey, {
      period_seconds: Number.isFinite(parsed)
        ? parsed * unitSeconds(periodUnit(rule.period_seconds))
        : 0,
    })
  }

  const updatePeriodUnit = (rule: AccessKeyCostLimitRuleDraft, unit: PeriodUnit): void => {
    updateRule(rule.clientKey, {
      period_seconds: periodValue(rule.period_seconds) * unitSeconds(unit),
    })
  }

  const amountLabel = t('accessKeys.drawer.costLimits.amount')
  const periodLabel = t('accessKeys.drawer.costLimits.period')
  const unitLabel = t('accessKeys.drawer.costLimits.unit')
  const totalLabel = t('accessKeys.drawer.costLimits.total')
  const periodicLabel = t('accessKeys.drawer.costLimits.periodic')

  return (
    <Stack gap={4}>
      <Stack as="section" gap={3}>
        <Toolbar
          label={totalLabel}
          startContent={
            <Stack gap={0.5}>
              <Heading level={3}>{totalLabel}</Heading>
              <Text as="p" type="supporting" color="secondary">
                {t('accessKeys.drawer.costLimits.totalDescription')}
              </Text>
            </Stack>
          }
          endContent={
            <Switch
              value={totalCount > 0}
              isDisabled={disabled}
              label={t('accessKeys.drawer.costLimits.enableTotal')}
              isLabelHidden
              size="sm"
              onChange={(enabled) => setKindEnabled('total', enabled)}
            />
          }
        />

        {totalCount > 0 && (
          <Stack gap={2}>
            {totalRules.map((rule) => {
              const runtime = runtimeFor(rule)
              return (
                <Stack as="article" key={rule.clientKey} gap={2} role="group" aria-label={totalLabel}>
                  <AmountCell
                    rule={rule}
                    label={amountLabel}
                    showLabel
                    disabled={disabled}
                    onChange={(next) => updateRule(rule.clientKey, { limit_usd: next })}
                  />
                  {runtime !== undefined && (
                    <RuleRuntime
                      runtime={runtime}
                      label={totalLabel}
                      tail={
                        runtime.status === 'exhausted'
                          ? t('accessKeys.costLimits.notAutomatic')
                          : undefined
                      }
                    />
                  )}
                </Stack>
              )
            })}
          </Stack>
        )}
      </Stack>

      <Divider />

      <Stack as="section" gap={3}>
        <Toolbar
          label={periodicLabel}
          startContent={
            <Stack gap={0.5}>
              <Heading level={3}>{periodicLabel}</Heading>
              <Text as="p" type="supporting" color="secondary">
                {t('accessKeys.drawer.costLimits.periodicDescription')}
              </Text>
            </Stack>
          }
          endContent={
            <Switch
              value={periodicCount > 0}
              isDisabled={disabled}
              label={t('accessKeys.drawer.costLimits.enablePeriodic')}
              isLabelHidden
              size="sm"
              onChange={(enabled) => setKindEnabled('periodic', enabled)}
            />
          }
        />

        {periodicCount > 0 && (
          <Stack gap={2}>
            {periodicRules.map((rule, index) => {
              const runtime = runtimeFor(rule)
              const showLabels = index === 0
              return (
                <Stack as="article" key={rule.clientKey} gap={2}>
                  <Stack
                    direction="horizontal"
                    align="end"
                    wrap="wrap"
                    gap={2}
                    role="group"
                    aria-label={periodicLabel}
                  >
                    <StackItem size="fill">
                      <AmountCell
                        rule={rule}
                        label={amountLabel}
                        showLabel={showLabels}
                        disabled={disabled}
                        onChange={(next) => updateRule(rule.clientKey, { limit_usd: next })}
                      />
                    </StackItem>
                    <Stack width={88}>
                      <TextInput
                        id={`cost-limit-period-${rule.clientKey}`}
                        label={periodLabel}
                        isLabelHidden={!showLabels}
                        size="sm"
                        width="100%"
                        value={String(periodValue(rule.period_seconds))}
                        isDisabled={disabled}
                        controlStyle={monoInputStyle}
                        inputMode="numeric"
                        hasAutoCorrect={false}
                        hasSpellCheck={false}
                        onChange={(raw) => updatePeriodValue(rule, raw)}
                      />
                    </Stack>
                    <Stack width={110}>
                      <Selector
                        label={unitLabel}
                        isLabelHidden={!showLabels}
                        size="sm"
                        width="100%"
                        options={periodUnitOptions}
                        value={periodUnit(rule.period_seconds)}
                        isDisabled={disabled}
                        onChange={(unit) => {
                          const periodUnitValue = periodUnits.find(
                            (candidate) => candidate.value === unit,
                          )
                          if (periodUnitValue) updatePeriodUnit(rule, periodUnitValue.value)
                        }}
                      />
                    </Stack>
                    <Stack direction="horizontal" align="center" gap={1}>
                      {index > 0 && (
                        <IconButton
                          variant="ghost"
                          size="sm"
                          label={t('accessKeys.drawer.costLimits.remove')}
                          icon={<Icon icon={X} size="sm" />}
                          isDisabled={disabled}
                          onClick={() => removeRule(rule.clientKey)}
                        />
                      )}
                      {index === periodicRules.length - 1 && (
                        <IconButton
                          variant="ghost"
                          size="sm"
                          label={t('accessKeys.drawer.costLimits.addPeriodic')}
                          icon={<Icon icon={Plus} size="sm" />}
                          isDisabled={disabled || periodicCount >= 10}
                          onClick={() => addRule('periodic')}
                        />
                      )}
                    </Stack>
                  </Stack>
                  {runtime !== undefined && (
                    <RuleRuntime
                      runtime={runtime}
                      label={periodicLabel}
                      tail={<CostLimitWindowTime rule={runtime} />}
                    />
                  )}
                </Stack>
              )
            })}
          </Stack>
        )}
      </Stack>
    </Stack>
  )
}
