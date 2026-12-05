import type { MessageId } from '@shared/i18n/message-ids'
import type { ChannelDto } from '@shared/control/resources/channels'
import type { RequestLogFilters } from '@shared/control/resources/request-logs'

export function chipLabel(
  key: keyof RequestLogFilters,
  value: unknown,
  t: (id: MessageId, values?: Record<string, string | number>) => string,
  accessKeyOptions: readonly { id: number; name: string }[] | undefined,
  channels: readonly ChannelDto[] | undefined,
): string {
    if (key === 'access_key_id') {
      const accessKey = accessKeyOptions?.find(({ id }) => id === value)
      return t('monitor.logs.filters.appliedAccessKey', {
        value: accessKey?.name ?? `#${value}`,
      })
    }
    if (key === 'channel_id') {
      const channel = channels?.find(({ channel_id }) => channel_id === value)
      return t('monitor.logs.filters.appliedChannel', {
        value: channel?.name ?? String(value),
      })
    }
    if (key === 'credential_id') {
      return t('monitor.logs.filters.appliedCredential', { value: String(value) })
    }
    if (key === 'upstream_model') {
      return t('monitor.logs.filters.appliedUpstreamModel', { value: String(value) })
    }
    if (key === 'model_consistency') {
      return t('monitor.logs.filters.appliedModelConsistency', {
        value: t(`monitor.logs.filters.modelConsistency.${String(value)}` as MessageId),
      })
    }
    if (key === 'request_id') {
      return t('monitor.logs.filters.appliedRequestId', { value: String(value) })
    }
    if (key === 'affinity_key') {
      return t('monitor.logs.filters.appliedAffinityKey', { value: String(value) })
    }
    if (key === 'protocol') return String(value)
    if (key === 'operation') {
      return t('monitor.logs.filters.appliedOperation', {
        value: t(`monitor.logs.operation.${String(value)}` as MessageId),
      })
    }
    if (key === 'failure_category') {
      return t(`monitor.logs.failureCategory.${String(value)}` as MessageId)
    }
    if (key === 'retry_state') {
      return t(`monitor.logs.filters.retryState.${String(value)}` as MessageId)
    }
    if (key === 'usage_state') {
      return t('monitor.logs.filters.appliedUsageState', {
        value: t(`monitor.logs.filters.usageState.${String(value)}` as MessageId),
      })
    }
    if (key === 'cost_state') {
      return t('monitor.logs.filters.appliedCostState', {
        value: t(`monitor.logs.filters.costState.${String(value)}` as MessageId),
      })
    }
    if (key === 'pricing_completeness') {
      return t('monitor.logs.filters.appliedCompleteness', {
        value: t(`monitor.logs.filters.completeness.${String(value)}` as MessageId),
      })
    }
    const labelKeys: Partial<Record<keyof RequestLogFilters, string>> = {
      stream: 'stream',
      final_status_code: 'finalStatusCode',
      usage_state: 'usageStateLabel',
      cost_state: 'costStateLabel',
      pricing_completeness: 'completenessLabel',
      cache_present: 'cachePresent',
      channel_id: 'channel',
      credential_id: 'credential',
      attempt_status_code: 'attemptStatusCode',
      error_code: 'errorCode',
    }
    const rangeKey = key.replace(/_nano_usd$/u, '_usd')
    const label = labelKeys[key]
      ? t(`monitor.logs.filters.${labelKeys[key]}` as MessageId)
      : t(`monitor.logs.filters.rangeFields.${rangeKey}` as MessageId)
    const display =
      typeof value === 'boolean' ? t(value ? 'monitor.logs.yes' : 'monitor.logs.no') : value
    return `${label} ${String(display)}`
  }
