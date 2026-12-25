import type { JSX, ReactNode } from 'react'
import { Badge, Button, HStack, ProgressBar, Selector, Text, VStack } from '@astryxdesign/core'
import { TableCell } from '@astryxdesign/core/Table'
import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'
import { RouteLink } from '../../app/route-link'
import type { useT } from '../../app/i18n'
import { ScheduleNumberInput } from './ScheduleNumberInput'
import { FIELD_BOUNDS, ROW_NUMBER_FIELDS, fieldKey, groupDetailHref } from './schedule-detail-model'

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
  return (
    <TableCell>
      <VStack gap={0.5} align="start">
        <Button
          type="button"
          variant="ghost"
          size="sm"
          label={entry.model_id}
          aria-label={rowLabel}
          aria-pressed={selectedRow === rowKeyValue}
          onClick={(event) => {
            event.stopPropagation()
            onRowChange(rowKeyValue)
          }}
        />
        <RouteLink
          to={groupDetailHref(group.group_id)}
          onClick={(event) => event.stopPropagation()}
        >
          <Text type="supporting" color={!group.enabled || !enabled ? 'disabled' : 'secondary'}>
            {group.group_name}
          </Text>
        </RouteLink>
        {entry.alias !== '' &&
          entry.alias !== detail.external_model &&
          entry.alias !== entry.model_id && (
            <Text type="supporting" color="secondary">
              {entry.alias}
            </Text>
          )}
        {derived && (
          <Text type="supporting" color="secondary">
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
  labels: Partial<SchedulePanelDetailViewProps['labels']>,
): ReactNode[] {
  const lines: ReactNode[] = []
  if (entry.runtime.state !== 'available') {
    lines.push(
      <Text key="health" type="supporting" color="accent">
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
      <Text key="empty" type="supporting" color="secondary">
        —
      </Text>,
    )
  }
  if (entry.runtime.failure_count > 0) {
    lines.push(
      <Text key="failures" type="supporting" color="secondary">
        {entry.runtime.failure_count} {text('failures')}
      </Text>,
    )
  }
  if (
    entry.effective_weight !== entry.weight ||
    entry.effective_concurrency_limit !== entry.concurrency_limit
  ) {
    lines.push(
      <Text key="weight" type="supporting" color="secondary">
        {labels.effectiveWeight ?? 'Effective weight'}: {entry.effective_weight}
      </Text>,
    )
  }
  if (entry.effective_concurrency_limit !== entry.concurrency_limit) {
    lines.push(
      <Text key="concurrency" type="supporting" color="secondary">
        {labels.effectiveConcurrencyLimit ?? 'Effective concurrency limit'}:{' '}
        {entry.effective_concurrency_limit}
      </Text>,
    )
  }
  if (entry.recovery_state !== 4) {
    lines.push(
      <Text key="recovery" type="supporting" color="secondary">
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
  reason,
  eligibility,
  labels,
}: Pick<SchedulePanelDetailViewProps, 't' | 'text'> & {
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  enabled: boolean
  reason: SchedulePanelDetailViewProps['rows'][number]['entry']['reason_code']
  eligibility: string | null
  labels: Partial<SchedulePanelDetailViewProps['labels']>
}): JSX.Element {
  const badgeVariant =
    reason === 'group_disabled' || (reason === 'entry_disabled' && !enabled)
      ? 'neutral'
      : (reason === null || reason === 'tier_demoted') && entry.routable
        ? 'success'
        : 'warning'
  const lines = statusLines(t, text, entry, eligibility, labels)

  return (
    <TableCell>
      <VStack gap={0.5} align="start">
        {eligibility !== null && <Badge variant={badgeVariant} label={eligibility} />}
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
  return (
    <TableCell>
      <VStack gap={0.5} align="start">
        <Text type="supporting">{formatCount(group.request_count)}</Text>
        <Text type="supporting" color="secondary">
          {group.request_count === 0 ? '—' : formatRate(group.success_rate)}
        </Text>
      </VStack>
    </TableCell>
  )
}

export function ScheduleSettingsCell({
  text,
  invalidInputs,
  pending,
  inputValue,
  setInput,
  entryReasoningValue,
  reasoningOptionsFor,
  setEntryReasoning,
  group,
  entry,
  index,
  derived,
  rowLabel,
}: Pick<
  SchedulePanelDetailViewProps,
  | 'text'
  | 'invalidInputs'
  | 'pending'
  | 'inputValue'
  | 'setInput'
  | 'entryReasoningValue'
  | 'reasoningOptionsFor'
  | 'setEntryReasoning'
> & {
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  index: number
  derived: boolean
  rowLabel: string
}): JSX.Element {
  return (
    <TableCell data-schedule-settings onClick={(event) => event.stopPropagation()}>
      <HStack gap={2} align="center" wrap="wrap">
        {ROW_NUMBER_FIELDS.map((field) => (
          <ScheduleNumberInput
            key={field}
            id={`${field}-${index}`}
            compact
            label={`${text(field)} ${rowLabel}`}
            value={inputValue(group.group_id, entry, field)}
            min={FIELD_BOUNDS[field].min}
            max={FIELD_BOUNDS[field].max}
            invalid={invalidInputs[fieldKey(group.group_id, entry.entry_id, field)] === true}
            invalidMessage={text('invalidValue')}
            disabled={pending || derived}
            onChange={(value) => setInput(group.group_id, entry, field, value)}
          />
        ))}
        <Selector
          label={`${text('reasoning')} ${rowLabel}`}
          isLabelHidden
          size="sm"
          value={entryReasoningValue(group.group_id, entry)}
          options={reasoningOptionsFor(group, entry)}
          isDisabled={pending || derived}
          onChange={(value) => setEntryReasoning(group.group_id, entry, value)}
        />
      </HStack>
    </TableCell>
  )
}

export function ScheduleShareCell({
  text,
  group,
  enabled,
  displayedShare,
}: Pick<SchedulePanelDetailViewProps, 'text'> & {
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  enabled: boolean
  displayedShare: string
}): JSX.Element {
  const sharePercent = Math.min(100, Math.max(0, Number(displayedShare)))
  return (
    <TableCell>
      <VStack gap={1} align="start">
        <Text
          type="supporting"

          color={!group.enabled || !enabled ? 'disabled' : 'primary'}
        >
          {`${displayedShare}%`}
        </Text>
        <ProgressBar value={sharePercent} max={100} label={text('share')} />
      </VStack>
    </TableCell>
  )
}
