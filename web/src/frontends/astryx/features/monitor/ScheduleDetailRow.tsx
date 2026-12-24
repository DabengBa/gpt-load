import { Text, Stack } from '@astryxdesign/core'
import { TableCell, TableRow } from '@astryxdesign/core/Table'
import { Fragment, type JSX } from 'react'
import { rowKey } from './schedule-detail-model'
import { contextKey } from './schedule-write-target'
import {
  ScheduleIdentityCell,
  ScheduleStatusCell,
  ScheduleMetricsCell,
  ScheduleSettingsCell,
  ScheduleShareCell,
} from './ScheduleDetailRowCells'
import { ScheduleActionsCell } from './ScheduleDetailRowActions'
import { styles } from './parts/schedulePanelDetailStyles'
import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'
import type { ScheduleRowConfig } from './schedule-detail-row-model'

export type ScheduleRowProps = {
  config: ScheduleRowConfig
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  index: number
  showPriority: boolean
}

function scheduleRowView(
  config: ScheduleRowConfig,
  group: ScheduleRowProps['group'],
  entry: ScheduleRowProps['entry'],
) {
  const rowKeyValue = rowKey(group.group_id, entry.entry_id)
  const derived = entry.entry_id.startsWith('derived:')
  const enabled = config.entryEnabled(group.group_id, entry)
  const reason = !group.enabled ? 'group_disabled' : !enabled ? 'entry_disabled' : entry.reason_code
  const eligibility =
    reason === 'entry_disabled' && enabled
      ? config.text('unknownReason')
      : reason !== null
        ? (config.labels.reasonLabels?.[reason] ?? config.text('unknownReason'))
        : entry.routable
          ? config.t('monitor.schedule.detail.schedulable')
          : config.text('unknownReason')
  return {
    rowKeyValue,
    derived,
    enabled,
    needsRecovery: entry.runtime.state !== 'available',
    rowChanged: Object.keys(config.draftMap[rowKeyValue] ?? {}).length > 0,
    rowLabel: `${entry.model_id} · ${group.group_name}`,
    reason,
    eligibility,
    toggleLabel: `${config.t(enabled ? 'monitor.schedule.detail.disableEntry' : 'monitor.schedule.detail.enableEntry')} ${entry.model_id} · ${group.group_name}`,
    toggleDisabled: config.pending || config.writeBlocks.has(contextKey(config.detail)) || derived,
    displayedShare: (config.shareValue(group.group_id, entry) * 100).toFixed(1),
  }
}

export function ScheduleRow({
  config,
  group,
  entry,
  index,
  showPriority,
}: ScheduleRowProps): JSX.Element {
  const view = scheduleRowView(config, group, entry)
  const {
    t,
    text,
    detail,
    selectedRow,
    draftMap,
    invalidInputs,
    pending,
    recovering,
    menuRow,
    setMenuRow,
    onRowChange,
    formatCount,
    formatRate,
    inputValue,
    setInput,
    entryReasoningValue,
    reasoningOptionsFor,
    setEntryReasoning,
    breakerRecoveryLabel,
    toggleEntryEnabled,
    recover,
    requestProbe,
    onOpenPrice,
  } = config
  const {
    rowKeyValue,
    derived,
    enabled,
    needsRecovery,
    rowChanged,
    rowLabel,
    reason,
    eligibility,
    toggleLabel,
    toggleDisabled,
    displayedShare,
  } = view
  return (
    <Fragment>
      {showPriority && (
        <TableRow xstyle={[styles.priorityGroup]} data-priority-group={entry.priority}>
          <TableCell role="rowheader" colSpan={6} xstyle={styles.priorityGroupLabel}>
            <Text as="span" type="inherit">
              {text('priority')} {entry.priority}
            </Text>
            <Stack as="span" aria-hidden="true" xstyle={styles.priorityRule}  />
          </TableCell>
        </TableRow>
      )}
      <TableRow
        data-row-key={rowKeyValue}
        onClick={() => onRowChange(rowKeyValue)}
        xstyle={[
          styles.row,
          selectedRow === rowKeyValue
            ? styles.rowSelected
            : rowChanged
              ? styles.rowChanged
              : styles.rowHover,
        ]}
      >
        <ScheduleIdentityCell
          text={text}
          detail={detail}
          selectedRow={selectedRow}
          onRowChange={onRowChange}
          group={group}
          entry={entry}
          rowKeyValue={rowKeyValue}
          derived={derived}
          enabled={enabled}
          rowLabel={rowLabel}
        />
        <ScheduleStatusCell
          t={t}
          text={text}
          labels={config.labels}
          entry={entry}
          enabled={enabled}
          reason={reason}
          eligibility={eligibility}
        />
        <ScheduleMetricsCell
          text={text}
          formatCount={formatCount}
          formatRate={formatRate}
          group={group}
        />
        <ScheduleSettingsCell
          text={text}
          invalidInputs={invalidInputs}
          pending={pending}

          inputValue={inputValue}
          setInput={setInput}
          entryReasoningValue={entryReasoningValue}
          reasoningOptionsFor={reasoningOptionsFor}
          setEntryReasoning={setEntryReasoning}
          group={group}
          entry={entry}
          index={index}
          derived={derived}
          rowLabel={rowLabel}
        />
        <ScheduleShareCell
          text={text}
          group={group}
          enabled={enabled}
          displayedShare={displayedShare}
        />
        <ScheduleActionsCell
          menu={{
            t,
            text,
            draftMap,
            invalidInputs,
            pending,
            menuRow,
            setMenuRow,
            inputValue,
            setInput,
            breakerRecoveryLabel,
            requestProbe,
            onOpenPrice,
            group,
            entry,
            index,
            rowKeyValue,
            derived,
            needsRecovery,
            rowLabel,
          }}
          enabled={enabled}
          toggleLabel={toggleLabel}
          toggleDisabled={toggleDisabled}
          recovering={recovering}
          toggleEntryEnabled={toggleEntryEnabled}
          recover={recover}
        />
      </TableRow>
    </Fragment>
  )
}
