import { HStack, Text } from '@astryxdesign/core'
import { TableCell, TableRow } from '@astryxdesign/core/Table'
import { Fragment, type JSX } from 'react'
import { hasOwn, rowKey } from './schedule-detail-model'
import { contextKey } from './schedule-write-target'
import {
  ScheduleIdentityCell,
  ScheduleStatusCell,
  ScheduleMetricsCell,
  ScheduleNumericStepperCell,
  ScheduleReasoningCell,
  ScheduleShareCell,
} from './ScheduleDetailRowCells'
import { ScheduleActionsCell } from './ScheduleDetailRowActions'
import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'
import type { ScheduleRowConfig } from './schedule-detail-row-model'

export type ScheduleTierSummary = {
  count: number
  activeWeight: number
  totalRequests: number
  rank: number
}

export type ScheduleRowProps = {
  config: ScheduleRowConfig
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  index: number
  showPriority: boolean
  tierSummary?: ScheduleTierSummary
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
  const draft = config.draftMap[rowKeyValue]
  return {
    rowKeyValue,
    derived,
    enabled,
    needsRecovery: entry.runtime.state !== 'available',
    rowLabel: `${entry.model_id} · ${group.group_name}`,
    reason,
    eligibility,
    priorityModified: draft !== undefined && hasOwn(draft, 'priority'),
    weightModified: draft !== undefined && hasOwn(draft, 'weight'),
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
  tierSummary,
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
    rowLabel,
    reason,
    eligibility,
    priorityModified,
    weightModified,
    toggleLabel,
    toggleDisabled,
    displayedShare,
  } = view
  const tierRank = tierSummary?.rank ?? 0
  const tierBadgeVariant = tierRank === 0 ? 'primary' : tierRank === 1 ? 'secondary' : 'fallback'
  const rowTone =
    !group.enabled || !enabled
      ? 'disabled'
      : entry.runtime.state === 'blacklisted'
        ? 'blacklisted'
        : entry.runtime.state === 'cooldown'
          ? 'cooldown'
          : 'schedulable'

  return (
    <Fragment>
      {showPriority && (
        <TableRow data-priority-group={entry.priority} data-schedule-tier-row="">
          <TableCell role="rowheader" colSpan={8}>
            <HStack align="center" gap={2} data-schedule-tier-band="">
              <Text as="span" data-schedule-tier-badge={tierBadgeVariant}>
                P{entry.priority}
              </Text>
              <Text as="span" type="supporting" weight="semibold" data-schedule-tier-title="">
                {text('priority')} {entry.priority}
              </Text>
              <Text as="span" aria-hidden="true" data-schedule-tier-rule="">
                {''}
              </Text>
              {tierSummary !== undefined && (
                <HStack as="span" align="center" gap={2} data-schedule-tier-meta="">
                  <Text as="span">
                    {t('monitor.schedule.detail.tierCandidates', {
                      count: tierSummary.count,
                    })}
                  </Text>
                  <Text as="span" aria-hidden="true">
                    ·
                  </Text>
                  <Text as="span">
                    {t('monitor.schedule.detail.tierWeight', {
                      weight: tierSummary.activeWeight,
                    })}
                  </Text>
                  {tierSummary.totalRequests > 0 && (
                    <>
                      <Text as="span" aria-hidden="true">
                        ·
                      </Text>
                      <Text as="span">
                        {t('monitor.schedule.detail.tierRequests', {
                          count: formatCount(tierSummary.totalRequests),
                        })}
                      </Text>
                    </>
                  )}
                </HStack>
              )}
            </HStack>
          </TableCell>
        </TableRow>
      )}
      <TableRow
        data-row-key={rowKeyValue}
        data-schedule-tier-primary={tierRank === 0 ? '' : undefined}
        onClick={() => onRowChange(rowKeyValue)}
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
          groupEnabled={group.enabled}
          reason={reason}
          eligibility={eligibility}
          rowTone={rowTone}
        />
        <ScheduleMetricsCell
          text={text}
          formatCount={formatCount}
          formatRate={formatRate}
          group={group}
        />
        <ScheduleNumericStepperCell
          t={t}
          text={text}
          field="priority"
          invalidInputs={invalidInputs}
          pending={pending}
          inputValue={inputValue}
          setInput={setInput}
          group={group}
          entry={entry}
          index={index}
          derived={derived}
          modified={priorityModified}
          rowLabel={rowLabel}
        />
        <ScheduleNumericStepperCell
          t={t}
          text={text}
          field="weight"
          invalidInputs={invalidInputs}
          pending={pending}
          inputValue={inputValue}
          setInput={setInput}
          group={group}
          entry={entry}
          index={index}
          derived={derived}
          modified={weightModified}
          rowLabel={rowLabel}
        />
        <ScheduleReasoningCell
          text={text}
          pending={pending}
          entryReasoningValue={entryReasoningValue}
          reasoningOptionsFor={reasoningOptionsFor}
          setEntryReasoning={setEntryReasoning}
          group={group}
          entry={entry}
          derived={derived}
          rowLabel={rowLabel}
        />
        <ScheduleShareCell
          text={text}
          group={group}
          enabled={enabled}
          displayedShare={displayedShare}
          isPrimaryTier={tierRank === 0}
          rowTone={rowTone}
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
