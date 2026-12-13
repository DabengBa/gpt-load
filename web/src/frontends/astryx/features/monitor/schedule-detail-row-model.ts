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
