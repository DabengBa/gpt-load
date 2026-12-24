import * as stylex from '@stylexjs/stylex'
import type { JSX } from 'react'
import { styles } from './parts/schedulePanelDetailStyles'
import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'
import { Button, Selector, Stack, Text } from '@astryxdesign/core'
import { TableCell } from '@astryxdesign/core/Table'
import { RouteLink } from '../../app/route-link'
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
    <TableCell xstyle={[styles.cell, styles.identity]}>
      <strong
        {...stylex.props(styles.cellStrong, (!group.enabled || !enabled) && styles.disabledContent)}
      >
        <Button
          type="button"
          variant="ghost"
          size="sm"
          label={entry.model_id}
          aria-label={rowLabel}
          aria-pressed={selectedRow === rowKeyValue}
          xstyle={styles.selectRow}
          onClick={(event) => {
            event.stopPropagation()
            onRowChange(rowKeyValue)
          }}
        />
      </strong>
      <RouteLink
        to={groupDetailHref(group.group_id)}
        {...stylex.props(styles.groupLink)}
        onClick={(event) => event.stopPropagation()}
      >
        {group.group_name}
      </RouteLink>
      {entry.alias !== '' &&
        entry.alias !== detail.external_model &&
        entry.alias !== entry.model_id && (
          <Text as="span" type="inherit" xstyle={styles.cellSmall}>
            {entry.alias}
          </Text>
        )}
      {derived && (
        <Text as="span" type="inherit" xstyle={styles.cellSmall}>
          {text('derivedReadOnly')}
        </Text>
      )}
    </TableCell>
  )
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
  return (
    <TableCell xstyle={[styles.cell, styles.statusCell]}>
      {eligibility !== null && (
        <Text
          as="span"
          type="inherit"
          xstyle={[
            styles.eligibility,
            reason === 'group_disabled' || (reason === 'entry_disabled' && !enabled)
              ? styles.statusDisabled
              : (reason === null || reason === 'tier_demoted') && entry.routable
                ? styles.statusAvailable
                : styles.statusWarningBadge,
          ]}
        >
          {eligibility}
        </Text>
      )}
      {entry.runtime.state !== 'available' && (
        <Text as="span" type="inherit" xstyle={[styles.cellSmall, styles.statusAttention]}>
          {t('monitor.schedule.detail.entryHealth')}:{' '}
          {entry.runtime.state === 'cooldown' ? text('cooldown') : text('blacklisted')}
        </Text>
      )}
      {eligibility === null &&
        entry.runtime.state === 'available' &&
        entry.runtime.failure_count === 0 &&
        '—'}
      {entry.runtime.failure_count > 0 && (
        <Text as="span" type="inherit" xstyle={styles.cellSmall}>
          {entry.runtime.failure_count} {text('failures')}
        </Text>
      )}
      {(entry.effective_weight !== entry.weight ||
        entry.effective_concurrency_limit !== entry.concurrency_limit) && (
        <Text as="span" type="inherit" xstyle={styles.cellSmall}>
          {labels.effectiveWeight ?? 'Effective weight'}: {entry.effective_weight}
        </Text>
      )}
      {entry.effective_concurrency_limit !== entry.concurrency_limit && (
        <Text as="span" type="inherit" xstyle={styles.cellSmall}>
          {labels.effectiveConcurrencyLimit ?? 'Effective concurrency limit'}:{' '}
          {entry.effective_concurrency_limit}
        </Text>
      )}
      {entry.recovery_state !== 4 && (
        <Text as="span" type="inherit" xstyle={styles.cellSmall}>
          {labels.recoveryState ?? 'Recovery state'}:{' '}
          {labels.recoveryPhases?.[entry.recovery_state] ?? entry.recovery_state}
          {` · ${entry.recovery_cycle} · ${entry.recovery_occupancy}`}
        </Text>
      )}
    </TableCell>
  )
}

export function ScheduleMetricsCell({
  text,
  formatCount,
  formatRate,
  group,
}: Pick<SchedulePanelDetailViewProps, 'text' | 'formatCount' | 'formatRate'> & {
  group: SchedulePanelDetailViewProps['rows'][number]['group']
}): JSX.Element {
  return (
    <TableCell xstyle={[styles.cell, styles.metrics]}>
      <Text as="span" type="inherit" xstyle={styles.metricValue}>
        <Text as="span" type="inherit" xstyle={styles.metricLabel}>
          {text('calls24h')}
        </Text>
        {formatCount(group.request_count)}
      </Text>
      <Text as="span" type="inherit" xstyle={[styles.metricValue, styles.metricRate]}>
        <Text as="span" type="inherit" xstyle={styles.metricLabel}>
          {text('successRate24h')}
        </Text>
        {group.request_count === 0 ? '—' : formatRate(group.success_rate)}
      </Text>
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
    <TableCell
      data-schedule-settings
      xstyle={[styles.cell, styles.settings]}
      onClick={(event) => event.stopPropagation()}
    >
      {/* Priority then weight: one definition so the visible
                            bounds and the accessible names cannot drift apart. */}
      {ROW_NUMBER_FIELDS.map((field) => (
        <Stack key={field} xstyle={styles.controlGroup}>
          <Text as="span" type="inherit" aria-hidden xstyle={styles.controlLabel}>
            {text(field)}
          </Text>
          <ScheduleNumberInput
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
        </Stack>
      ))}
      <Stack xstyle={styles.controlGroup}>
        <Text as="span" type="inherit" aria-hidden xstyle={styles.controlLabel}>
          {text('reasoning')}
        </Text>
        <Selector
          label={`${text('reasoning')} ${rowLabel}`}
          isLabelHidden
          size="sm"
          width="100%"
          controlXstyle={styles.selector}
          value={entryReasoningValue(group.group_id, entry)}
          options={reasoningOptionsFor(group, entry)}
          isDisabled={pending || derived}
          onChange={(value) => setEntryReasoning(group.group_id, entry, value)}
        />
      </Stack>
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
  return (
    <TableCell
      xstyle={[
        styles.cell,
        styles.cellShare,
        (!group.enabled || !enabled) && styles.disabledContent,
      ]}
    >
      <Text as="span" type="inherit" xstyle={styles.shareLabel}>
        {text('share')}{' '}
      </Text>
      {`${displayedShare}%`}
      <Text
        as="div"
        type="inherit"
        display="block"
        data-share-track
        aria-hidden="true"
        xstyle={styles.shareTrack}
      >
        <Stack
          data-share-fill
          xstyle={styles.shareFill(`${Math.min(100, Math.max(0, Number(displayedShare)))}%`)}
        />
      </Text>
    </TableCell>
  )
}
