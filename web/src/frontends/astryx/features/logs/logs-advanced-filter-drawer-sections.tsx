import { Collapsible, Grid, Heading, Selector, Stack, Text, TextInput } from '@astryxdesign/core'
import type { MessageId } from '@shared/i18n/message-ids'

import { monoInputStyle } from '../../components/mono-input-style'
import {
  rangeFields,
  type AdvancedFilterSectionProps,
  type FilterTextFieldProps,
} from './logs-advanced-filter-drawer-sections-model'

function FilterTextField({
  inputMode,
  autoComplete = 'off',
  hasAutoCorrect = false,
  hasSpellCheck = false,
  size = 'sm',
  ...props
}: FilterTextFieldProps) {
  return (
    <TextInput
      size={size}
      autoComplete={autoComplete}
      hasAutoCorrect={hasAutoCorrect}
      hasSpellCheck={hasSpellCheck}
      inputMode={inputMode}
      {...props}
    />
  )
}

export function AdvancedFilterRequestSection({
  t,
  draft,
  options,
  error,
  onUpdateField,
  selfScoped,
  accessKeysFailed,
}: AdvancedFilterSectionProps) {
  const o = options!
  return (
    <Stack as="section" gap={3}>
      <Heading level={3}>
        {t('monitor.logs.filters.sections.request')}
      </Heading>
      <Grid columns={{ minWidth: 200, max: 2 }} gap={3}>
        {selfScoped !== true && (
          <Selector
            id="logs-access-key"
            label={t('monitor.logs.filters.accessKey')}
            options={o.accessKeyOptions()}
            value={draft.access_key_id}
            onChange={(value) => onUpdateField('access_key_id', value)}
            isDisabled={accessKeysFailed}
            status={error('access_key_id')}
          />
        )}
        {selfScoped !== true && (
          <FilterTextField
            id="logs-affinity-key"
            label={t('monitor.logs.filters.affinityKey')}
            controlStyle={monoInputStyle}
            value={draft.affinity_key}
            onChange={(value) => onUpdateField('affinity_key', value)}
            status={error('affinity_key')}
          />
        )}
        <Selector
          id="logs-protocol"
          label={t('monitor.logs.filters.protocol')}
          options={o.protocolOptions()}
          value={draft.protocol}
          onChange={(value) => onUpdateField('protocol', value)}
        />
        <Selector
          id="logs-operation"
          label={t('monitor.logs.filters.operation')}
          options={o.operationOptions()}
          value={draft.operation}
          onChange={(value) => onUpdateField('operation', value)}
        />
        <FilterTextField
          id="logs-request-id"
          label={t('monitor.logs.filters.requestId')}
          controlStyle={monoInputStyle}
          value={draft.request_id}
          onChange={(value) => onUpdateField('request_id', value)}
          status={error('request_id')}
        />
        <Selector
          id="logs-stream"
          label={t('monitor.logs.filters.stream')}
          options={o.booleanOptions()}
          value={draft.stream}
          onChange={(value) => onUpdateField('stream', value)}
        />
      </Grid>
    </Stack>
  )
}

export function AdvancedFilterAttemptSection({
  t,
  draft,
  options,
  error,
  onUpdateField,
  channelsFailed,
  activeAttemptFilterCount,
}: AdvancedFilterSectionPropsAlias) {
  const o = options!
  const channelLabel = t('monitor.logs.filters.channel')
  return (
    <Collapsible
      defaultIsOpen={(activeAttemptFilterCount ?? 0) > 0}
      trigger={
        <Text as="span" type="body" weight="semibold">
          {t('monitor.logs.filters.sections.attempt')}
          {(activeAttemptFilterCount ?? 0) > 0 ? ` · ${activeAttemptFilterCount}` : ''}
        </Text>
      }
    >
      <Stack paddingBlock={2}>
        <Grid columns={{ minWidth: 200, max: 2 }} gap={3}>
          {channelsFailed ? (
            <FilterTextField
              id="logs-channel"
              label={channelLabel}
              value={draft.channel_id}
              onChange={(value) => onUpdateField('channel_id', value)}
              status={error('channel_id')}
            />
          ) : (
            <Selector
              id="logs-channel"
              label={channelLabel}
              options={o.channelOptions()}
              value={draft.channel_id}
              onChange={(value) => onUpdateField('channel_id', value)}
              status={error('channel_id')}
            />
          )}
          <FilterTextField
            id="logs-credential"
            label={t('monitor.logs.filters.credential')}
            value={draft.credential_id}
            onChange={(value) => onUpdateField('credential_id', value)}
            status={error('credential_id')}
          />
          <FilterTextField
            id="logs-upstream-model"
            label={t('monitor.logs.filters.upstreamModel')}
            value={draft.upstream_model}
            onChange={(value) => onUpdateField('upstream_model', value)}
            status={error('upstream_model')}
          />
          <Selector
            id="logs-model-consistency"
            label={t('monitor.logs.filters.modelConsistencyLabel')}
            options={o.modelConsistencyOptions()}
            value={draft.model_consistency}
            onChange={(value) => onUpdateField('model_consistency', value)}
          />
          <Selector
            id="logs-retry-state"
            label={t('monitor.logs.filters.retryStateLabel')}
            options={o.retryOptions()}
            value={draft.retry_state}
            onChange={(value) => onUpdateField('retry_state', value)}
          />
          <Selector
            id="logs-affinity-outcome"
            label={t('monitor.logs.filters.affinityOutcomeLabel')}
            options={o.affinityOutcomeOptions()}
            value={draft.affinity_outcome}
            onChange={(value) => onUpdateField('affinity_outcome', value)}
          />
          <FilterTextField
            id="logs-retry-min"
            label={t('monitor.logs.filters.retryMin')}
            value={draft.retry_count_min}
            onChange={(value) => onUpdateField('retry_count_min', value)}
            status={error('retry_count_min')}
          />
          <FilterTextField
            id="logs-retry-max"
            label={t('monitor.logs.filters.retryMax')}
            value={draft.retry_count_max}
            onChange={(value) => onUpdateField('retry_count_max', value)}
            status={error('retry_count_max')}
          />
          <FilterTextField
            id="logs-attempt-code"
            label={t('monitor.logs.filters.attemptStatusCode')}
            value={draft.attempt_status_code}
            onChange={(value) => onUpdateField('attempt_status_code', value)}
            status={error('attempt_status_code')}
          />
          <Selector
            id="logs-failure"
            label={t('monitor.logs.filters.failureCategory')}
            options={o.failureOptions()}
            value={draft.failure_category}
            onChange={(value) => onUpdateField('failure_category', value)}
          />
          <FilterTextField
            id="logs-error-code"
            label={t('monitor.logs.filters.errorCode')}
            value={draft.error_code}
            onChange={(value) => onUpdateField('error_code', value)}
            status={error('error_code')}
          />
        </Grid>
      </Stack>
    </Collapsible>
  )
}

type AdvancedFilterSectionPropsAlias = AdvancedFilterSectionProps

export function AdvancedFilterResultSection({
  t,
  draft,
  options,
  error,
  onUpdateField,
  activeResultFilterCount,
}: AdvancedFilterSectionProps) {
  const o = options!
  return (
    <Collapsible
      defaultIsOpen={(activeResultFilterCount ?? 0) > 0}
      trigger={
        <Text as="span" type="body" weight="semibold">
          {t('monitor.logs.filters.sections.result')}
          {(activeResultFilterCount ?? 0) > 0 ? ` · ${activeResultFilterCount}` : ''}
        </Text>
      }
    >
      <Stack paddingBlock={2}>
        <Grid columns={{ minWidth: 200, max: 2 }} gap={3}>
          <FilterTextField
            id="logs-final-code"
            label={t('monitor.logs.filters.finalStatusCode')}
            value={draft.final_status_code}
            onChange={(value) => onUpdateField('final_status_code', value)}
            status={error('final_status_code')}
          />
          <Selector
            id="logs-usage-state"
            label={t('monitor.logs.filters.usageStateLabel')}
            options={o.usageOptions()}
            value={draft.usage_state}
            onChange={(value) => onUpdateField('usage_state', value)}
          />
          <Selector
            id="logs-cost-state"
            label={t('monitor.logs.filters.costStateLabel')}
            options={o.costOptions()}
            value={draft.cost_state}
            onChange={(value) => onUpdateField('cost_state', value)}
          />
          <Selector
            id="logs-completeness"
            label={t('monitor.logs.filters.completenessLabel')}
            options={o.completenessOptions()}
            value={draft.pricing_completeness}
            onChange={(value) => onUpdateField('pricing_completeness', value)}
          />
          <Selector
            id="logs-cache"
            label={t('monitor.logs.filters.cachePresent')}
            options={o.booleanOptions()}
            value={draft.cache_present}
            onChange={(value) => onUpdateField('cache_present', value)}
          />
        </Grid>
      </Stack>
    </Collapsible>
  )
}

export function AdvancedFilterRangeSection({
  t,
  draft,
  error,
  onUpdateField,
  activeRangeFilterCount,
}: AdvancedFilterSectionProps) {
  return (
    <Collapsible
      defaultIsOpen={(activeRangeFilterCount ?? 0) > 0}
      trigger={
        <Text as="span" type="body" weight="semibold">
          {t('monitor.logs.filters.sections.ranges')}
          {(activeRangeFilterCount ?? 0) > 0 ? ` · ${activeRangeFilterCount}` : ''}
        </Text>
      }
    >
      <Stack paddingBlock={2}>
        <Grid columns={{ minWidth: 200, max: 2 }} gap={3}>
          {rangeFields.map((field) => (
            <FilterTextField
              key={field}
              id={`logs-${field}`}
              label={t(`monitor.logs.filters.rangeFields.${field}` as MessageId)}
              value={draft[field]}
              onChange={(value) => onUpdateField(field, value)}
              status={error(field)}
            />
          ))}
        </Grid>
      </Stack>
    </Collapsible>
  )
}
