import { useMemo } from 'react'

import type { AccessKeyOptionDto } from '@shared/control/types'
import type { ChannelDto } from '@shared/control/resources/channels'
import type { RequestLogFilters } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'

import type { AppliedChip } from './LogsFilterForm'
import { chipLabel } from './logs-view-chip-label'

const allAdvancedFilterKeys: readonly (keyof RequestLogFilters)[] = [
  'channel_id',
  'credential_id',
  'upstream_model',
  'model_consistency',
  'access_key_id',
  'request_id',
  'protocol',
  'operation',
  'stream',
  'final_status_code',
  'usage_state',
  'cost_state',
  'pricing_completeness',
  'cache_present',
  'attempt_status_code',
  'failure_category',
  'error_code',
  'retry_state',
  'retry_count_min',
  'retry_count_max',
  'first_response_min_ms',
  'first_response_max_ms',
  'duration_min_ms',
  'duration_max_ms',
  'input_tokens_min',
  'input_tokens_max',
  'output_tokens_min',
  'output_tokens_max',
  'cost_min_nano_usd',
  'cost_max_nano_usd',
  'affinity_key',
]

const accessKeyForbiddenFilterKeys: ReadonlySet<keyof RequestLogFilters> = new Set([
  'group_id',
  'channel_id',
  'credential_id',
  'upstream_model',
  'model_consistency',
  'access_key_id',
  'attempt_status_code',
  'failure_category',
  'error_code',
  'retry_state',
  'retry_count_min',
  'retry_count_max',
  'affinity_key',
])

export function useLogsViewDerivations({
  t,
  isAccessKey,
  appliedFilters,
  groupsData,
  channelsData,
  accessKeyOptionsData,
}: {
  t: (id: MessageId, values?: Record<string, string | number>) => string
  isAccessKey: boolean
  appliedFilters: RequestLogFilters
  groupsData: { id: number; name: string; provider_url: string | null }[] | undefined
  channelsData: { items: ChannelDto[] } | undefined
  accessKeyOptionsData: AccessKeyOptionDto[] | undefined
}) {
  const groupNames = useMemo<Record<number, string>>(
    () => Object.fromEntries((groupsData ?? []).map((group) => [group.id, group.name])),
    [groupsData],
  )
  const groupProviderUrls = useMemo<Record<number, string>>(
    () =>
      Object.fromEntries(
        (groupsData ?? [])
          .filter((group) => group.provider_url !== null)
          .map((group) => [group.id, group.provider_url as string]),
      ),
    [groupsData],
  )
  const channelsByID = useMemo<Record<string, ChannelDto>>(
    () =>
      Object.fromEntries(
        (channelsData?.items ?? []).map((channel) => [channel.channel_id, channel]),
      ),
    [channelsData],
  )
  const advancedFilterKeys = isAccessKey
    ? allAdvancedFilterKeys.filter((key) => !accessKeyForbiddenFilterKeys.has(key))
    : allAdvancedFilterKeys
  const advancedCount = advancedFilterKeys.filter((key) => appliedFilters[key] !== undefined).length
  const hasNonTimeFilters = Object.keys(appliedFilters).some(
    (key) => key !== 'from_ms' && key !== 'to_ms' && key !== 'limit',
  )
  const appliedChips = useMemo<AppliedChip[]>(() => {
    const values: AppliedChip[] = []
    for (const key of advancedFilterKeys) {
      const value = appliedFilters[key]
      if (value === undefined) continue
      values.push({
        key,
        label: chipLabel(key, value, t, accessKeyOptionsData, channelsData?.items),
      })
    }
    return values
    // eslint-disable-next-line react-hooks/exhaustive-deps -- chipLabel reads t + option data
  }, [appliedFilters, isAccessKey, groupsData, channelsData, accessKeyOptionsData, t])
  return {
    groupNames,
    groupProviderUrls,
    channelsByID,
    advancedCount,
    hasNonTimeFilters,
    appliedChips,
  }
}
