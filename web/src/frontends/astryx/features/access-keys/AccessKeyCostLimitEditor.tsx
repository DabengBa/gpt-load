import * as stylex from '@stylexjs/stylex'
import {
  IconButton,
  Selector,
  Switch,
  TextInput,
  Icon,
  Heading,
  VStack,
  Text,
  HStack,
  Stack,
} from '@astryxdesign/core'
import { ProgressBar } from '@astryxdesign/core/ProgressBar'
import { Plus, X } from 'lucide-react'
import { useState, type ReactNode } from 'react'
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
import { styles } from './parts/accessKeyCostLimitStyles'
import { monoInputStyle } from '../../components/mono-input-style'

const quotaProgressVariants = {
  success: 'success',
  warning: 'warning',
  danger: 'error',
} as const

const quotaProgressStyles = stylex.create({
  root: {
    minWidth: 0,
    flexGrow: 1,
  },
})

/** Bordered multi-control box that owns the focus ring for its cells. */
function InputGroup({
  label,
  periodic,
  children,
}: {
  label: string
  periodic: boolean
  children: ReactNode
}) {
  const [focused, setFocused] = useState(false)
  return (
    <Stack
      xstyle={[
        styles.inputGroup,
        periodic ? styles.inputGroupPeriodic : styles.inputGroupTotal,
        focused && styles.inputGroupFocused,
      ]}
      role="group"
      aria-label={label}
      onFocusCapture={() => setFocused(true)}
      onBlurCapture={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
          setFocused(false)
        }
      }}
    >
      {children}
    </Stack>
  )
}

/**
 * USD amount cell. Total and periodic rows render the same control — same
 * `id`, same mono/embedded styling, same decimal attrs — so the cell lives
 * here instead of being spelled out in both branches.
 */
function AmountCell({
  rule,
  label,
  disabled,
  onChange,
}: {
  rule: AccessKeyCostLimitRuleDraft
  label: string
  disabled: boolean
  onChange: (next: string) => void
}) {
  return (
    <TextInput
      id={`cost-limit-amount-${rule.clientKey}`}
      label={label}
      isLabelHidden
      size="sm"
      value={rule.limit_usd}
      isDisabled={disabled}
      startIcon={
        <Text as="span" type="inherit" aria-hidden="true">
          $
        </Text>
      }
      controlXstyle={[styles.embeddedCell, styles.embeddedTextInput]}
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

/** Runtime row: remaining-quota bar + percent text + trailing status cell. */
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
    <Text as="div" type="inherit" display="block">
      <Stack xstyle={styles.runtime} data-quota-tone={tone}>
        <ProgressBar
          value={percent}
          variant={quotaProgressVariants[tone]}
          label={label}
          formatValueLabel={() => valueText}
          isLabelHidden
          xstyle={quotaProgressStyles.root}
        />
        <strong {...stylex.props(styles.runtimeValue, tail === undefined && styles.runtimeTail)}>
          {valueText}
        </strong>
        {tail !== undefined && (
          <Text as="span" type="inherit" xstyle={styles.runtimeTail}>
            {tail}
          </Text>
        )}
      </Stack>
      <Text as="div" type="inherit" display="block">
        {t('accessKeys.costLimits.amounts', {
          used: formatUSD(runtime.used_usd, intl.locale),
          reserved: formatUSD(runtime.reserved_usd, intl.locale),
          remaining: formatUSD(runtime.remaining_usd, intl.locale),
        })}
      </Text>
    </Text>
  )
}

/**
 * Port of classic `AccessKeyCostLimitEditor.vue` — `modelValue` maps to
 * `value`/`onChange`. The enable switches materialize as "add one rule when
 * enabling an empty section, drop all rules of the kind when disabling".
 */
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

  // `totalEnabled`/`periodicEnabled` computed setters in classic.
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
    <Stack xstyle={styles.editor}>
      <section {...stylex.props(styles.section)}>
        <VStack as="header" xstyle={styles.sectionHeader}>
          <Text as="div" type="inherit" display="block" xstyle={styles.sectionIntro}>
            <Heading level={3} xstyle={styles.sectionTitle}>
              {totalLabel}
            </Heading>
            <Text as="p" display="block" xstyle={styles.sectionDescription}>
              {t('accessKeys.drawer.costLimits.totalDescription')}
            </Text>
          </Text>
          <HStack xstyle={styles.sectionToggle}>
            <Switch
              value={totalCount > 0}
              isDisabled={disabled}
              label={t('accessKeys.drawer.costLimits.enableTotal')}
              isLabelHidden
              size="sm"
              onChange={(enabled) => setKindEnabled('total', enabled)}
            />
          </HStack>
        </VStack>

        {totalCount > 0 && (
          <Stack xstyle={styles.sectionContent}>
            <Stack xstyle={[styles.fieldsHeader, styles.fieldsHeaderTotal]}>
              <Text as="span" type="inherit">
                {amountLabel}
              </Text>
            </Stack>
            {totalRules.map((rule) => {
              const runtime = runtimeFor(rule)
              return (
                <article key={rule.clientKey} {...stylex.props(styles.rule)}>
                  <InputGroup label={totalLabel} periodic={false}>
                    <AmountCell
                      rule={rule}
                      label={amountLabel}
                      disabled={disabled}
                      onChange={(next) => updateRule(rule.clientKey, { limit_usd: next })}
                    />
                  </InputGroup>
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
                </article>
              )
            })}
          </Stack>
        )}
      </section>

      <section {...stylex.props(styles.section, styles.sectionSibling)}>
        <VStack as="header" xstyle={styles.sectionHeader}>
          <Text as="div" type="inherit" display="block" xstyle={styles.sectionIntro}>
            <Heading level={3} xstyle={styles.sectionTitle}>
              {periodicLabel}
            </Heading>
            <Text as="p" display="block" xstyle={styles.sectionDescription}>
              {t('accessKeys.drawer.costLimits.periodicDescription')}
            </Text>
          </Text>
          <HStack xstyle={styles.sectionToggle}>
            <Switch
              value={periodicCount > 0}
              isDisabled={disabled}
              label={t('accessKeys.drawer.costLimits.enablePeriodic')}
              isLabelHidden
              size="sm"
              onChange={(enabled) => setKindEnabled('periodic', enabled)}
            />
          </HStack>
        </VStack>

        {periodicCount > 0 && (
          <Stack xstyle={styles.sectionContent}>
            <Stack xstyle={[styles.fieldsHeader, styles.fieldsHeaderPeriodic]}>
              <Text as="span" type="inherit">
                {amountLabel}
              </Text>
              <Text as="span" type="inherit">
                {periodLabel}
              </Text>
              <Text as="span" type="inherit">
                {unitLabel}
              </Text>
              <Stack as="span" aria-hidden="true" />
            </Stack>
            <Stack xstyle={styles.ruleList}>
              {periodicRules.map((rule, index) => {
                const runtime = runtimeFor(rule)
                return (
                  <article key={rule.clientKey} {...stylex.props(styles.rule)}>
                    <Stack xstyle={styles.ruleRow}>
                      <InputGroup label={periodicLabel} periodic>
                        <AmountCell
                          rule={rule}
                          label={amountLabel}
                          disabled={disabled}
                          onChange={(next) => updateRule(rule.clientKey, { limit_usd: next })}
                        />
                        <TextInput
                          id={`cost-limit-period-${rule.clientKey}`}
                          label={periodLabel}
                          isLabelHidden
                          size="sm"
                          value={String(periodValue(rule.period_seconds))}
                          isDisabled={disabled}
                          controlXstyle={[
                            styles.embeddedCell,
                            styles.embeddedTextInput,
                            styles.embeddedDivider,
                          ]}
                          controlStyle={monoInputStyle}
                          inputMode="numeric"
                          hasAutoCorrect={false}
                          hasSpellCheck={false}
                          onChange={(raw) => updatePeriodValue(rule, raw)}
                        />
                        <Selector
                          label={unitLabel}
                          isLabelHidden
                          variant="ghost"
                          size="sm"
                          width="100%"
                          options={periodUnitOptions}
                          value={periodUnit(rule.period_seconds)}
                          isDisabled={disabled}
                          controlXstyle={[
                            styles.embeddedCell,
                            styles.embeddedDivider,
                            styles.embeddedSelector,
                          ]}
                          onChange={(unit) => {
                            const periodUnitValue = periodUnits.find(
                              (candidate) => candidate.value === unit,
                            )
                            if (periodUnitValue) updatePeriodUnit(rule, periodUnitValue.value)
                          }}
                        />
                      </InputGroup>
                      <Stack xstyle={styles.ruleActions}>
                        {index > 0 ? (
                          <IconButton
                            variant="ghost"
                            size="sm"
                            label={t('accessKeys.drawer.costLimits.remove')}
                            icon={<Icon icon={X} size="sm" />}
                            isDisabled={disabled}
                            xstyle={disabled ? styles.ruleActionTint : styles.ruleRemoveTint}
                            onClick={() => removeRule(rule.clientKey)}
                          />
                        ) : (
                          <Stack as="span" aria-hidden="true" />
                        )}
                        {index === periodicRules.length - 1 ? (
                          <IconButton
                            variant="ghost"
                            size="sm"
                            label={t('accessKeys.drawer.costLimits.addPeriodic')}
                            icon={<Icon icon={Plus} size="sm" />}
                            isDisabled={disabled || periodicCount >= 10}
                            xstyle={
                              disabled || periodicCount >= 10
                                ? styles.ruleActionTint
                                : styles.ruleAddTint
                            }
                            onClick={() => addRule('periodic')}
                          />
                        ) : (
                          <Stack as="span" aria-hidden="true" />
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
                  </article>
                )
              })}
            </Stack>
          </Stack>
        )}
      </section>
    </Stack>
  )
}
