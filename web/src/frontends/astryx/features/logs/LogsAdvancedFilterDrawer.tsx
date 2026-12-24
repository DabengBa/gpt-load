import * as stylex from '@stylexjs/stylex'
import { Button, Text } from '@astryxdesign/core'
import type { FormEvent, JSX } from 'react'

import { enabledDataProtocols } from '@shared/control/protocols'
import type { ChannelDto } from '@shared/control/resources/channels'
import type { AccessKeyOptionDto } from '@shared/control/types'
import {
  requestLogCostStates,
  requestLogFailureCategories,
  requestLogModelConsistencies,
  requestLogOperations,
  requestLogPricingCompleteness,
  requestLogRetryStates,
  requestLogAffinityOutcomes,
  requestLogUsageStates,
  type LogFilterDraft,
  type LogFilterErrors,
} from '@shared/domain/monitor/log-filters'
import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../../app/i18n'
import { DetailPanel } from '../../components/DetailPanel'
import { styles } from './logs-advanced-filter-drawer.styles'
import {
  AdvancedFilterAttemptSection,
  AdvancedFilterRangeSection,
  AdvancedFilterRequestSection,
  AdvancedFilterResultSection,
} from './logs-advanced-filter-drawer-sections'
import {
  rangeFields,
  type SelectorOption,
  type AdvancedFilterOptions,
  type AdvancedFilterError,
  type AdvancedFilterSectionProps,
} from './logs-advanced-filter-drawer-sections-model'

function createFilterOptions(
  t: (id: MessageId, values?: Record<string, string | number>) => string,
  draft: LogFilterDraft,
  accessKeys: AccessKeyOptionDto[],
  channels: ChannelDto[],
) {
  const option = (value: string, label: string): SelectorOption => ({ value, label })

  function booleanOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.any')),
      option('true', t('monitor.logs.yes')),
      option('false', t('monitor.logs.no')),
    ]
  }

  function protocolOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.anyProtocol')),
      ...enabledDataProtocols.map((value) => option(value, value)),
    ]
  }

  function operationOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.anyOperation')),
      ...requestLogOperations.map((value) =>
        option(value, t(`monitor.logs.operation.${value}` as MessageId)),
      ),
    ]
  }

  function usageOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.any')),
      ...requestLogUsageStates.map((value) =>
        option(value, t(`monitor.logs.filters.usageState.${value}` as MessageId)),
      ),
    ]
  }

  function costOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.any')),
      ...requestLogCostStates.map((value) =>
        option(value, t(`monitor.logs.filters.costState.${value}` as MessageId)),
      ),
    ]
  }

  function completenessOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.any')),
      ...requestLogPricingCompleteness.map((value) =>
        option(value, t(`monitor.logs.filters.completeness.${value}` as MessageId)),
      ),
    ]
  }

  function failureOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.any')),
      ...requestLogFailureCategories.map((value) =>
        option(value, t(`monitor.logs.failureCategory.${value}` as MessageId)),
      ),
    ]
  }

  function retryOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.any')),
      ...requestLogRetryStates.map((value) =>
        option(value, t(`monitor.logs.filters.retryState.${value}` as MessageId)),
      ),
    ]
  }

  function modelConsistencyOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.any')),
      ...requestLogModelConsistencies.map((value) =>
        option(value, t(`monitor.logs.filters.modelConsistency.${value}` as MessageId)),
      ),
    ]
  }
  function affinityOutcomeOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.anyAffinityOutcome')),
      ...requestLogAffinityOutcomes.map((value) =>
        option(value, t(`monitor.logs.filters.affinityOutcome.${value}` as MessageId)),
      ),
    ]
  }

  function accessKeyOptions(): SelectorOption[] {
    return [
      option('', t('monitor.logs.filters.anyAccessKey')),
      ...accessKeys.map((key) => option(String(key.id), `${key.name} · #${key.id}`)),
    ]
  }

  function channelOptions(): SelectorOption[] {
    const options = [option('', t('monitor.logs.filters.anyChannel'))]
    if (
      draft.channel_id !== '' &&
      !channels.some((channel) => channel.channel_id === draft.channel_id)
    ) {
      options.push(option(draft.channel_id, draft.channel_id))
    }
    return [...options, ...channels.map((channel) => option(channel.channel_id, channel.name))]
  }
  return {
    booleanOptions,
    protocolOptions,
    operationOptions,
    usageOptions,
    costOptions,
    completenessOptions,
    failureOptions,
    retryOptions,
    affinityOutcomeOptions,
    modelConsistencyOptions,
    accessKeyOptions,
    channelOptions,
  }
}

export interface LogsAdvancedFilterDrawerProps {
  open: boolean
  draft: LogFilterDraft
  errors: LogFilterErrors
  accessKeys: AccessKeyOptionDto[]
  channels: ChannelDto[]
  accessKeysFailed: boolean
  channelsFailed: boolean
  onOpenChange: (open: boolean) => void
  onUpdateField: (field: keyof LogFilterDraft, value: string) => void
  onApply: () => void
  onReset: () => void
  /**
   * Classic `selfScoped` (access-key session view): hides the access-key and
   * affinity-key fields plus the whole retry-attempt section, which a scoped
   * principal is not allowed to filter on.
   */
  selfScoped?: boolean
}

/**
 * Advanced request-log filter drawer — classic LogsAdvancedFilterDrawer.vue
 * with AppDrawer(ledger) + FormField + AppSelect/raw inputs. Maps to
 * DetailPanel + Selector/TextInput (which compose Field internally, so
 * `status` replaces the FormField error plumbing); emits become
 * `onOpenChange`, `onUpdateField`, `onApply`, `onReset`. The classic `apply`
 * emit only notified the parent — the parent owns `open` and decides whether
 * the drawer closes, so Apply here never touches `onOpenChange`.
 */
export function LogsAdvancedFilterDrawer({
  open,
  draft,
  errors,
  accessKeys,
  channels,
  accessKeysFailed,
  channelsFailed,
  onOpenChange,
  onUpdateField,
  onApply,
  onReset,
  selfScoped,
}: LogsAdvancedFilterDrawerProps): JSX.Element {
  const t = useT()

  const activeAttemptFilterCount = [
    draft.channel_id,
    draft.credential_id,
    draft.upstream_model,
    draft.model_consistency,
    draft.retry_state,
    draft.affinity_outcome,
    draft.retry_count_min,
    draft.retry_count_max,
    draft.attempt_status_code,
    draft.failure_category,
    draft.error_code,
  ].filter((value) => value !== '').length
  const activeResultFilterCount = [
    draft.final_status_code,
    draft.usage_state,
    draft.cost_state,
    draft.pricing_completeness,
    draft.cache_present,
  ].filter((value) => value !== '').length
  const activeRangeFilterCount = rangeFields.filter((field) => draft[field] !== '').length

  const options: AdvancedFilterOptions = createFilterOptions(t, draft, accessKeys, channels)
  function error(field: keyof LogFilterDraft): AdvancedFilterError | undefined {
    const key = errors[field]
    return key === undefined || key === ''
      ? undefined
      : { type: 'error', message: t(key as MessageId) }
  }

  function submit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault()
    onApply()
  }

  return (
    <DetailPanel
      isOpen={open}
      onOpenChange={onOpenChange}
      title={t('monitor.logs.filters.advancedTitle')}

      footer={
        <Text as="div" type="inherit" display="block" xstyle={styles.footer}>
          <Button variant="secondary" label={t('monitor.logs.filters.reset')} onClick={onReset} />
          <Text as="span" type="inherit" xstyle={styles.footerActions}>
            <Button
              variant="secondary"
              label={t('common.cancel')}
              onClick={() => onOpenChange(false)}
            />
            <Button variant="primary" label={t('monitor.logs.filters.apply')} onClick={onApply} />
          </Text>
        </Text>
      }
    >
      <form {...stylex.props(styles.form)} onSubmit={submit}>
        <AdvancedFilterRequestSection
          {...({
            t,
            draft,
            options,
            error,
            onUpdateField,
            selfScoped,
            accessKeysFailed,
          } satisfies AdvancedFilterSectionProps)}
        />
        {selfScoped !== true && (
          <AdvancedFilterAttemptSection
            {...({
              t,
              draft,
              options,
              error,
              onUpdateField,
              channelsFailed,
              activeAttemptFilterCount,
            } satisfies AdvancedFilterSectionProps)}
          />
        )}
        <AdvancedFilterResultSection
          {...({
            t,
            draft,
            options,
            error,
            onUpdateField,
            activeResultFilterCount,
          } satisfies AdvancedFilterSectionProps)}
        />
        <AdvancedFilterRangeSection
          {...({
            t,
            draft,
            error,
            onUpdateField,
            activeRangeFilterCount,
          } satisfies AdvancedFilterSectionProps)}
        />
      </form>
    </DetailPanel>
  )
}
