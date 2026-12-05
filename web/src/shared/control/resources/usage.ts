import { keepPreviousData, type QueryFunctionContext } from '@tanstack/query-core'
import type { ApiClient } from '@shared/http/client'
import {
  normalizeUsageBreakdownSort,
  normalizeUsageBreakdownSortDirection,
  type UsageFilters,
  type UsageReportDto,
} from './usage/contracts'
import { normalizeUsageFilters, usageQueryIdentity } from './usage/filters'
import { projectUsageReport } from './usage/projections'

export { normalizeUsageFilters, usageQueryIdentity }

export type {
  UsageDistributionDimension,
  UsageDistributionMetric,
  UsageRange,
  UsageBreakdownPageSize,
  UsageBreakdownSort,
  UsageBreakdownSortDirection,
  UsageFilters,
  UsageAggregateDto,
  UsageDistributionAggregateDto,
  UsageReportDto,
  UsageBreakdownScope,
  UsageAttemptAggregateDto,
  UsageBreakdownRowDto,
  UsageHistoryPointDto,
  UsageBreakdownDto,
  UsageDistributionDto,
} from './usage/contracts'

export {
  usageRanges,
  defaultUsageBreakdownSort,
  normalizeUsageBreakdownSort,
  defaultUsageBreakdownSortDirectionFor,
  normalizeUsageBreakdownSortDirection,
} from './usage/contracts'

export {
  projectUsageAggregate,
  projectUsageBreakdown,
  projectUsageReport,
} from './usage/projections'

export async function getUsageReport(
  client: ApiClient,
  filters: UsageFilters,
  signal?: AbortSignal,
): Promise<UsageReportDto> {
  const normalized = normalizeUsageFilters(filters)
  const breakdownSort = normalizeUsageBreakdownSort(normalized.breakdown_sort)
  const breakdownSortDirection = normalizeUsageBreakdownSortDirection(
    normalized.breakdown_sort_direction,
    breakdownSort,
  )
  const params = new URLSearchParams([['range', normalized.range]])
  if (normalized.group_id !== undefined) params.append('group_id', String(normalized.group_id))
  if (normalized.channel_id !== undefined) params.append('channel_id', normalized.channel_id)
  if (normalized.credential_id !== undefined) {
    params.append('credential_id', String(normalized.credential_id))
  }
  if (normalized.upstream_model !== undefined) {
    params.append('upstream_model', normalized.upstream_model)
  }
  if (normalized.client_model !== undefined) params.append('client_model', normalized.client_model)
  params.append('breakdown_page', String(normalized.breakdown_page))
  params.append('breakdown_page_size', String(normalized.breakdown_page_size))
  params.append('breakdown_sort', breakdownSort)
  params.append('breakdown_sort_direction', breakdownSortDirection)

  const report = projectUsageReport(
    await client.request(`/api/usage?${params.toString()}`, {
      method: 'GET',
      signal,
      headers: { 'X-GPTLoad-Usage-History': '1' },
    }),
  )
  return report
}

export function usageQueryOptions(client: ApiClient, filters: UsageFilters, intervalMs?: number) {
  return {
    queryKey: usageQueryIdentity(filters),
    queryFn: ({ signal }: QueryFunctionContext) => getUsageReport(client, filters, signal),
    placeholderData: keepPreviousData,
    staleTime: Number.POSITIVE_INFINITY,
    refetchOnMount: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    ...(intervalMs !== undefined
      ? {
          refetchInterval: intervalMs,
          refetchIntervalInBackground: false,
          refetchOnWindowFocus: false,
        }
      : {}),
  }
}
