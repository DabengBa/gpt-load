import { controlQueryKeys } from '@shared/control/query-keys'
import {
  defaultUsageBreakdownSortDirectionFor,
  normalizeUsageBreakdownSort,
  normalizeUsageBreakdownSortDirection,
  type UsageFilters,
} from './contracts'

export function normalizeUsageFilters(filters: UsageFilters): UsageFilters {
  const rawBreakdownSort = filters.breakdown_sort
  const breakdownSort = normalizeUsageBreakdownSort(rawBreakdownSort)
  const result: UsageFilters = {
    range: filters.range,
    breakdown_page: normalizeUsagePage(filters.breakdown_page),
    breakdown_page_size: normalizeUsagePageSize(filters.breakdown_page_size),
    breakdown_sort: breakdownSort,
  }
  if (filters.group_id !== undefined) result.group_id = filters.group_id
  if (filters.channel_id !== undefined) result.channel_id = filters.channel_id
  if (filters.credential_id !== undefined) result.credential_id = filters.credential_id
  if (filters.upstream_model !== undefined) result.upstream_model = filters.upstream_model
  if (filters.client_model !== undefined) result.client_model = filters.client_model
  result.breakdown_sort_direction =
    rawBreakdownSort === breakdownSort
      ? normalizeUsageBreakdownSortDirection(filters.breakdown_sort_direction, breakdownSort)
      : defaultUsageBreakdownSortDirectionFor(breakdownSort)
  return result
}

function normalizeUsagePage(value: unknown): number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : 1
}

function normalizeUsagePageSize(value: unknown): UsageFilters['breakdown_page_size'] {
  return value === 50 || value === 100 ? value : 20
}

export function usageQueryIdentity(filters: UsageFilters) {
  return controlQueryKeys.usage.report(normalizeUsageFilters(filters))
}
