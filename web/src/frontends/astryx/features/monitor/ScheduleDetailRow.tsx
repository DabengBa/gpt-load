import * as stylex from '@stylexjs/stylex'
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

export type ScheduleRowConfig = Pick<
  SchedulePanelDetailViewProps,
  | 't'
  | 'text'
  | 'labels'
  | 'selectedRow'
  | 'draftMap'
  | 'invalidInputs'
  | 'pending'
  | 'recovering'
  | 'writeBlocks'
  | 'menuRow'
  | 'setMenuRow'
  | 'onRowChange'
  | 'entryEnabled'
  | 'shareValue'
  | 'formatCount'
  | 'formatRate'
  | 'inputValue'
  | 'setInput'
  | 'entryReasoningValue'
  | 'reasoningOptionsFor'
  | 'setEntryReasoning'
  | 'breakerRecoveryLabel'
  | 'toggleEntryEnabled'
  | 'recover'
  | 'requestProbe'
  | 'onOpenPrice'
> & { detail: NonNullable<SchedulePanelDetailViewProps['detail']> }

export function scheduleRowConfig(
  props: SchedulePanelDetailViewProps,
  detail: NonNullable<SchedulePanelDetailViewProps['detail']>,
): ScheduleRowConfig {
  return {
    detail,
    t: props.t,
    text: props.text,
    labels: props.labels,
    selectedRow: props.selectedRow,
    draftMap: props.draftMap,
    invalidInputs: props.invalidInputs,
    pending: props.pending,
    recovering: props.recovering,
    writeBlocks: props.writeBlocks,
    menuRow: props.menuRow,
    setMenuRow: props.setMenuRow,
    onRowChange: props.onRowChange,
    entryEnabled: props.entryEnabled,
    shareValue: props.shareValue,
    formatCount: props.formatCount,
    formatRate: props.formatRate,
    inputValue: props.inputValue,
    setInput: props.setInput,
    entryReasoningValue: props.entryReasoningValue,
    reasoningOptionsFor: props.reasoningOptionsFor,
    setEntryReasoning: props.setEntryReasoning,
    breakerRecoveryLabel: props.breakerRecoveryLabel,
    toggleEntryEnabled: props.toggleEntryEnabled,
    recover: props.recover,
    requestProbe: props.requestProbe,
    onOpenPrice: props.onOpenPrice,
  }
}

type ScheduleRowProps = {
  config: ScheduleRowConfig
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  index: number
  showPriority: boolean
}

export function ScheduleRow({
  config,
  group,
  entry,
  index,
  showPriority,
}: ScheduleRowProps): JSX.Element {
  const {
    t,
    text,
    detail,
    labels,
    selectedRow,
    draftMap,
    invalidInputs,
    pending,
    recovering,
    writeBlocks,
    menuRow,
    setMenuRow,
    onRowChange,
    entryEnabled,
    shareValue,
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
  const rowKeyValue = rowKey(group.group_id, entry.entry_id)
  const derived = entry.entry_id.startsWith('derived:')
  const enabled = entryEnabled(group.group_id, entry)
  const needsRecovery = entry.runtime.state !== 'available'
  const rowChanged = Object.keys(draftMap[rowKeyValue] ?? {}).length > 0
  const rowLabel = `${entry.model_id} · ${group.group_name}`
  const reason = !group.enabled ? 'group_disabled' : !enabled ? 'entry_disabled' : entry.reason_code
  const eligibility =
    reason === 'entry_disabled' && enabled
      ? text('unknownReason')
      : reason !== null
        ? (labels.reasonLabels?.[reason] ?? text('unknownReason'))
        : entry.routable
          ? t('monitor.schedule.detail.schedulable')
          : text('unknownReason')
  const toggleLabel = `${t(enabled ? 'monitor.schedule.detail.disableEntry' : 'monitor.schedule.detail.enableEntry')} ${rowLabel}`
  const toggleDisabled = pending || writeBlocks.has(contextKey(detail)) || derived
  const displayedShare = (shareValue(group.group_id, entry) * 100).toFixed(1)
  return (
    <Fragment>
      {showPriority && (
        <div
          role="row"
          data-priority-group={entry.priority}

          {...stylex.props(styles.priorityGroup)}
        >
          <span role="rowheader" aria-colspan={6}>
            {text('priority')} {entry.priority}
          </span>
          <span aria-hidden="true" {...stylex.props(styles.priorityRule)} />
        </div>
      )}
      <div
        data-row-key={rowKeyValue}
        role="row"
        onClick={() => onRowChange(rowKeyValue)}
        {...stylex.props(
          styles.row,
          selectedRow === rowKeyValue
            ? styles.rowSelected
            : rowChanged
              ? styles.rowChanged
              : styles.rowHover,
        )}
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
      </div>
    </Fragment>
  )
}
