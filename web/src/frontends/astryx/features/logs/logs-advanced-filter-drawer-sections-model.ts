import type { TextInputProps } from '@astryxdesign/core'
import type { LogFilterDraft } from '@shared/domain/monitor/log-filters'
import type { MessageId } from '@shared/i18n/message-ids'
type T = (id: MessageId, values?: Record<string, string | number>) => string

export type FilterTextFieldProps = Omit<TextInputProps, 'inputMode'> & {
  inputMode?: TextInputProps['inputMode']
}

export interface SelectorOption {
  value: string
  label: string
}

export const rangeFields = [
  'first_response_min_ms',
  'first_response_max_ms',
  'duration_min_ms',
  'duration_max_ms',
  'input_tokens_min',
  'input_tokens_max',
  'output_tokens_min',
  'output_tokens_max',
  'cost_min_usd',
  'cost_max_usd',
] as const satisfies readonly (keyof LogFilterDraft)[]

export type AdvancedFilterError = { type: 'error'; message: string } | undefined

export interface AdvancedFilterOptions {
  booleanOptions: () => SelectorOption[]
  protocolOptions: () => SelectorOption[]
  operationOptions: () => SelectorOption[]
  usageOptions: () => SelectorOption[]
  costOptions: () => SelectorOption[]
  completenessOptions: () => SelectorOption[]
  failureOptions: () => SelectorOption[]
  retryOptions: () => SelectorOption[]
  affinityOutcomeOptions: () => SelectorOption[]
  modelConsistencyOptions: () => SelectorOption[]
  accessKeyOptions: () => SelectorOption[]
  channelOptions: () => SelectorOption[]
}

export interface AdvancedFilterSectionProps {
  t: T
  draft: LogFilterDraft
  options?: AdvancedFilterOptions
  error: (field: keyof LogFilterDraft) => AdvancedFilterError
  onUpdateField: (field: keyof LogFilterDraft, value: string) => void
  selfScoped?: boolean
  accessKeysFailed?: boolean
  channelsFailed?: boolean
  activeAttemptFilterCount?: number
  activeResultFilterCount?: number
  activeRangeFilterCount?: number
}
