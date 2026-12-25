import type { JSX, ReactNode } from 'react'
import {
  Button,
  HStack,
  Icon,
  IconButton,
  ProgressBar,
  Selector,
  StatusDot,
  Text,
  VStack,
} from '@astryxdesign/core'
import { TableCell } from '@astryxdesign/core/Table'
import { ExternalLink, Minus, Plus } from 'lucide-react'
import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'
import { RouteLink } from '../../app/route-link'
import type { useT } from '../../app/i18n'
import { ScheduleNumberInput } from './ScheduleNumberInput'
import { FIELD_BOUNDS, fieldKey, groupDetailHref } from './schedule-detail-model'

function modelFamily(modelId: string): 'gpt' | 'gemini' | 'claude' | 'other' {
  const lower = modelId.toLowerCase()
  if (lower.includes('gpt') || lower.includes('o1') || lower.includes('o3') || lower.includes('o4')) {
    return 'gpt'
  }
  if (lower.includes('gemini')) return 'gemini'
  if (lower.includes('claude')) return 'claude'
  return 'other'
}

function reasoningSignalLevel(value: string): 'low' | 'medium' | 'high' | 'none' {
  const lower = value.toLowerCase()
  if (lower === 'low' || lower === 'minimal') return 'low'
  if (lower === 'medium') return 'medium'
  if (lower === 'high' || lower === 'xhigh' || lower === 'max') return 'high'
  return 'none'
}

export function ScheduleIdentityCell({
  text,
  detail,
  selectedRow,
  onRowChange,
  group,
  entry,
  rowKeyValue,
  derived,
  enabled,
  rowLabel,
}: Pick<SchedulePanelDetailViewProps, 'text' | 'selectedRow' | 'onRowChange'> & {
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  rowKeyValue: string
  derived: boolean
  enabled: boolean
  rowLabel: string
  detail: NonNullable<SchedulePanelDetailViewProps['detail']>
}): JSX.Element {
  const family = modelFamily(entry.model_id)
  return (
    <TableCell>
      <VStack gap={0.5} align="start" data-schedule-id="" data-schedule-dim="">
        <HStack align="center" gap={1.5} data-schedule-model-line="">
          <Text as="span" aria-hidden="true" data-schedule-family-dot={family}>
            {''}
          </Text>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            label={entry.model_id}
            aria-label={rowLabel}
            aria-pressed={selectedRow === rowKeyValue}
            data-schedule-model-btn=""
            onClick={(event) => {
              event.stopPropagation()
              onRowChange(rowKeyValue)
            }}
          />
        </HStack>
        <RouteLink
          to={groupDetailHref(group.group_id)}
          data-schedule-group-link=""
          onClick={(event) => event.stopPropagation()}
        >
          <HStack as="span" align="center" gap={1}>
            <Text
              as="span"
              type="supporting"
              color={!group.enabled || !enabled ? 'disabled' : 'secondary'}
            >
              {group.group_name}
            </Text>
            <Text as="span" aria-hidden="true" data-schedule-group-ext="">
              <Icon icon={ExternalLink} size="xsm" />
            </Text>
          </HStack>
        </RouteLink>
        {entry.alias !== '' &&
          entry.alias !== detail.external_model &&
          entry.alias !== entry.model_id && (
            <Text as="span" type="supporting" color="secondary" data-schedule-id-sub="">
              {entry.alias}
            </Text>
          )}
        {derived && (
          <Text as="span" type="supporting" color="secondary" data-schedule-id-sub="">
            {text('derivedReadOnly')}
          </Text>
        )}
      </VStack>
    </TableCell>
  )
}

type Translate = ReturnType<typeof useT>

function statusLines(
  t: Translate,
  text: Pick<SchedulePanelDetailViewProps, 'text'>['text'],
  entry: SchedulePanelDetailViewProps['rows'][number]['entry'],
  eligibility: string | null,
  enabled: boolean,
  groupEnabled: boolean,
  labels: Partial<SchedulePanelDetailViewProps['labels']>,
): ReactNode[] {
  const lines: ReactNode[] = []
  if (!groupEnabled || !enabled) {
    lines.push(
      <Text key="excluded" type="supporting" color="secondary" data-schedule-status-sub="">
        {t('monitor.schedule.detail.excludedFromShare')}
      </Text>,
    )
  }
  if (entry.runtime.state !== 'available') {
    lines.push(
      <Text key="health" type="supporting" color="accent" data-schedule-status-sub="">
        {t('monitor.schedule.detail.entryHealth')}:{' '}
        {entry.runtime.state === 'cooldown' ? text('cooldown') : text('blacklisted')}
      </Text>,
    )
  }
  if (
    eligibility === null &&
    entry.runtime.state === 'available' &&
    entry.runtime.failure_count === 0
  ) {
    lines.push(
      <Text key="empty" type="supporting" color="secondary" data-schedule-status-sub="">
        —
      </Text>,
    )
  }
  if (entry.runtime.failure_count > 0) {
    lines.push(
      <Text key="failures" type="supporting" color="secondary" data-schedule-status-sub="">
        {entry.runtime.failure_count} {text('failures')}
      </Text>,
    )
  }
  if (
    entry.effective_weight !== entry.weight ||
    entry.effective_concurrency_limit !== entry.concurrency_limit
  ) {
    lines.push(
      <Text key="weight" type="supporting" color="secondary" data-schedule-status-sub="">
        {labels.effectiveWeight ?? 'Effective weight'}: {entry.effective_weight}
      </Text>,
    )
  }
  if (entry.effective_concurrency_limit !== entry.concurrency_limit) {
    lines.push(
      <Text key="concurrency" type="supporting" color="secondary" data-schedule-status-sub="">
        {labels.effectiveConcurrencyLimit ?? 'Effective concurrency limit'}:{' '}
        {entry.effective_concurrency_limit}
      </Text>,
    )
  }
  if (entry.recovery_state !== 4) {
    lines.push(
      <Text key="recovery" type="supporting" color="secondary" data-schedule-status-sub="">
        {labels.recoveryState ?? 'Recovery state'}:{' '}
        {labels.recoveryPhases?.[entry.recovery_state] ?? entry.recovery_state}
        {` · ${entry.recovery_cycle} · ${entry.recovery_occupancy}`}
      </Text>,
    )
  }
  return lines
}

export function ScheduleStatusCell({
  t,
  text,
  entry,
  enabled,
  groupEnabled,
  reason,
  eligibility,
  labels,
  rowTone,
}: Pick<SchedulePanelDetailViewProps, 't' | 'text'> & {
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  enabled: boolean
  groupEnabled: boolean
  reason: SchedulePanelDetailViewProps['rows'][number]['entry']['reason_code']
  eligibility: string | null
  labels: Partial<SchedulePanelDetailViewProps['labels']>
  rowTone: 'schedulable' | 'cooldown' | 'blacklisted' | 'disabled'
}): JSX.Element {
  const dotVariant =
    reason === 'group_disabled' || (reason === 'entry_disabled' && !enabled)
      ? 'neutral'
      : rowTone === 'blacklisted'
        ? 'error'
        : rowTone === 'cooldown'
          ? 'warning'
          : (reason === null || reason === 'tier_demoted') && entry.routable
            ? 'success'
            : 'warning'
  const lines = statusLines(t, text, entry, eligibility, enabled, groupEnabled, labels)

  return (
    <TableCell>
      <VStack gap={0.5} align="start" data-schedule-state={rowTone}>
        {eligibility !== null && (
          <HStack as="span" align="center" gap={1.5} data-schedule-status-pill={dotVariant}>
            <StatusDot variant={dotVariant} label={eligibility} aria-hidden="true" />
            <Text as="span" type="supporting" weight="medium">
              {eligibility}
            </Text>
          </HStack>
        )}
        {lines}
      </VStack>
    </TableCell>
  )
}

export function ScheduleMetricsCell({
  formatCount,
  formatRate,
  group,
}: Pick<SchedulePanelDetailViewProps, 'text' | 'formatCount' | 'formatRate'> & {
  group: SchedulePanelDetailViewProps['rows'][number]['group']
}): JSX.Element {
  const zero = group.request_count === 0
  const rateTone = zero ? 'none' : group.success_rate >= 0.99 ? 'great' : 'good'
  return (
    <TableCell>
      <VStack gap={0.5} align="end" data-schedule-metrics="" data-schedule-dim="">
        <Text as="span" data-schedule-req={zero ? 'zero' : 'active'}>
          {formatCount(group.request_count)}
        </Text>
        <Text as="span" data-schedule-rate={rateTone}>
          {zero ? '—' : formatRate(group.success_rate)}
        </Text>
      </VStack>
    </TableCell>
  )
}

export function ScheduleNumericStepperCell({
  t,
  text,
  field,
  invalidInputs,
  pending,
  inputValue,
  setInput,
  group,
  entry,
  index,
  derived,
  modified,
  rowLabel,
}: Pick<SchedulePanelDetailViewProps, 't' | 'text' | 'invalidInputs' | 'pending' | 'inputValue' | 'setInput'> & {
  field: 'priority' | 'weight'
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  index: number
  derived: boolean
  modified: boolean
  rowLabel: string
}): JSX.Element {
  const bounds = FIELD_BOUNDS[field]
  const raw = inputValue(group.group_id, entry, field)
  const numeric = /^\d+$/.test(raw) ? Number(raw) : null
  const invalid = invalidInputs[fieldKey(group.group_id, entry.entry_id, field)] === true
  const disabled = pending || derived

  function step(delta: number): void {
    if (disabled || numeric === null || !Number.isSafeInteger(numeric)) return
    const next = numeric + delta
    if (next < bounds.min || (bounds.max !== undefined && next > bounds.max)) return
    setInput(group.group_id, entry, field, String(next))
  }

  return (
    <TableCell data-schedule-settings onClick={(event) => event.stopPropagation()}>
      <HStack justify="center" align="center" data-schedule-dim="">
        <HStack
          align="center"
          gap={0}
          data-schedule-stepper={invalid ? 'invalid' : modified ? 'modified' : ''}
        >
          <IconButton
            variant="ghost"
            size="sm"
            data-schedule-step-btn=""
            isDisabled={disabled || numeric === null || numeric <= bounds.min}
            label={`${t('monitor.schedule.detail.decrease')} ${text(field)} ${rowLabel}`}
            icon={<Icon icon={Minus} size="xsm" />}
            onClick={() => step(-1)}
          />
          <ScheduleNumberInput
            id={`${field}-${index}`}
            compact
            label={`${text(field)} ${rowLabel}`}
            value={raw}
            min={bounds.min}
            max={bounds.max}
            invalid={invalid}
            invalidMessage={text('invalidValue')}
            disabled={disabled}
            onChange={(value) => setInput(group.group_id, entry, field, value)}
          />
          <IconButton
            variant="ghost"
            size="sm"
            data-schedule-step-btn=""
            isDisabled={
              disabled || numeric === null || (bounds.max !== undefined && numeric >= bounds.max)
            }
            label={`${t('monitor.schedule.detail.increase')} ${text(field)} ${rowLabel}`}
            icon={<Icon icon={Plus} size="xsm" />}
            onClick={() => step(1)}
          />
        </HStack>
      </HStack>
    </TableCell>
  )
}

export function ScheduleReasoningCell({
  text,
  pending,
  entryReasoningValue,
  reasoningOptionsFor,
  setEntryReasoning,
  group,
  entry,
  derived,
  rowLabel,
}: Pick<
  SchedulePanelDetailViewProps,
  'text' | 'pending' | 'entryReasoningValue' | 'reasoningOptionsFor' | 'setEntryReasoning'
> & {
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  derived: boolean
  rowLabel: string
}): JSX.Element {
  const value = entryReasoningValue(group.group_id, entry)
  const level = reasoningSignalLevel(value)
  return (
    <TableCell data-schedule-settings onClick={(event) => event.stopPropagation()}>
      <HStack justify="center" align="center" data-schedule-dim="">
        <HStack align="center" gap={1.5} data-schedule-reasoning={level}>
          <HStack as="span" align="end" aria-hidden="true" data-schedule-sig={level}>
            <Text as="span">{''}</Text>
            <Text as="span">{''}</Text>
            <Text as="span">{''}</Text>
          </HStack>
          <Selector
            label={`${text('reasoning')} ${rowLabel}`}
            isLabelHidden
            size="sm"
            value={value}
            options={reasoningOptionsFor(group, entry)}
            isDisabled={pending || derived}
            onChange={(next) => setEntryReasoning(group.group_id, entry, next)}
          />
        </HStack>
      </HStack>
    </TableCell>
  )
}

export function ScheduleShareCell({
  text,
  group,
  enabled,
  displayedShare,
  isPrimaryTier,
  rowTone,
}: Pick<SchedulePanelDetailViewProps, 'text'> & {
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  enabled: boolean
  displayedShare: string
  isPrimaryTier: boolean
  rowTone: 'schedulable' | 'cooldown' | 'blacklisted' | 'disabled'
}): JSX.Element {
  const sharePercent = Math.min(100, Math.max(0, Number(displayedShare)))
  const active = group.enabled && enabled
  const barVariant =
    rowTone === 'cooldown'
      ? 'warning'
      : rowTone === 'blacklisted'
        ? 'error'
        : isPrimaryTier
          ? 'success'
          : 'accent'
  return (
    <TableCell>
      <VStack gap={1} align="end" data-schedule-share="" data-schedule-dim="">
        <Text as="span" data-schedule-share-val={active ? '' : 'zero'}>
          {`${displayedShare}%`}
        </Text>
        <HStack as="span" data-schedule-share-track="">
          <ProgressBar
            value={sharePercent}
            max={100}
            label={text('share')}
            isLabelHidden
            variant={barVariant}
          />
        </HStack>
      </VStack>
    </TableCell>
  )
}
