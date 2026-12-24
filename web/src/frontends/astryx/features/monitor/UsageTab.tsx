import { useQuery } from '@tanstack/react-query'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { useImperativeHandle, useMemo, useSyncExternalStore, type Ref } from 'react'

import { controlQueryKeys } from '@shared/control/query-keys'
import { listChannels } from '@shared/control/resources/channels'
import { groupOptionsQueryOptions } from '@shared/control/resources/groups'
import {
  normalizeUsageBreakdownSort,
  normalizeUsageBreakdownSortDirection,
  usageQueryOptions,
  type UsageBreakdownSort,
  type UsageBreakdownSortDirection,
  type UsageFilters,
} from '@shared/control/resources/usage'
import {
  applyUsageFilterDraft,
  createUsageFilterDraft,
  parseAppliedUsageFilters,
  type UsageFilterDraft,
  validateUsageFilterDraft,
} from '@shared/domain/monitor/usage-filters'
import { pagePath } from '@shared/routing/page-routes'
import { scopeAccessKeyUsageFilters, usageMonitorQuery } from '@shared/routing/monitor-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'

import { useAppServices } from '../../app/services'
import { useCollectionLoading } from '../../app/collection-loading'
import { useT } from '../../app/i18n'
import { UsageTabContent } from './UsageTabContent'
import { UsageFilterBar } from './UsageFilterBar'
import { useUsageFilterDraftState } from './useUsageFilterDraftState'

export interface UsageTabHandle {
  refresh: () => Promise<void>
}

export function UsageTab({
  handleRef,
  refreshPending,
  onRefresh,
}: {
  handleRef?: Ref<UsageTabHandle>
  refreshPending: boolean
  onRefresh: () => void
}) {
  const t = useT()
  const navigate = useNavigate()
  const { apiClient, authSession } = useAppServices()
  const sessionState = useSyncExternalStore(authSession.subscribe, authSession.getState)
  const isAccessKey = sessionState.principalType === 'access_key'

  const rawSearch = useRouterState({
    select: (state) => state.location.search as SharedRouteQuery,
  })
  const monitorPath = pagePath('monitor')

  const appliedFilters = useMemo(() => {
    const filters = parseAppliedUsageFilters(rawSearch)
    return isAccessKey ? scopeAccessKeyUsageFilters(filters) : filters
  }, [rawSearch, isAccessKey])
  const breakdownSort = normalizeUsageBreakdownSort(appliedFilters.breakdown_sort)
  const breakdownSortDirection = normalizeUsageBreakdownSortDirection(
    appliedFilters.breakdown_sort_direction,
    breakdownSort,
  )
  // Resets the draft whenever the applied filter fields change — signature
  // adjustment is isolated in a hook that preserves the render-time timing.
  const [draftState, setDraftState] = useUsageFilterDraftState(appliedFilters)
  const draft = draftState.draft
  const filterErrors = draftState.errors

  const groupsQuery = useQuery(groupOptionsQueryOptions(apiClient, !isAccessKey))
  const channelsQuery = useQuery({
    queryKey: controlQueryKeys.channels.list(''),
    queryFn: ({ signal }) => listChannels(apiClient, '', signal),
    enabled: !isAccessKey,
    staleTime: Number.POSITIVE_INFINITY,
    refetchOnMount: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
  const usageQuery = useQuery(usageQueryOptions(apiClient, appliedFilters))
  const report = usageQuery.data

  const loading = useCollectionLoading(
    {
      pending: usageQuery.isPending,
      placeholder: usageQuery.isPlaceholderData,
      fetching: usageQuery.isFetching,
      hasData: report !== undefined,
      itemCount: report?.breakdown.rows.length ?? 0,
    },
    { fallbackRows: 5 },
  )
  const usageRefreshing =
    loading.refreshing ||
    (!isAccessKey && groupsQuery.data !== undefined && groupsQuery.isFetching) ||
    (!isAccessKey && channelsQuery.data !== undefined && channelsQuery.isFetching)

  function navigateUsage(filters: UsageFilters): Promise<void> {
    const scopedFilters = isAccessKey ? scopeAccessKeyUsageFilters(filters) : filters
    return navigate({
      to: monitorPath,
      search: usageMonitorQuery(scopedFilters),
      resetScroll: false,
    }) as Promise<void>
  }

  function updateDraftField(field: keyof UsageFilterDraft, value: string): void {
    setDraftState((prev) => ({
      ...prev,
      draft: { ...prev.draft, [field]: value },
    }))
  }

  async function applyFilters(): Promise<void> {
    const errors = validateUsageFilterDraft(draft)
    setDraftState((prev) => ({ ...prev, errors }))
    if (Object.keys(errors).length > 0) return
    await navigateUsage({
      ...applyUsageFilterDraft(draft),
      breakdown_sort: breakdownSort,
      breakdown_sort_direction: breakdownSortDirection,
    })
  }

  async function resetFilters(): Promise<void> {
    setDraftState((prev) => ({
      ...prev,
      draft: createUsageFilterDraft({ range: appliedFilters.range }),
      errors: {},
    }))
    await navigateUsage({
      range: appliedFilters.range,
      breakdown_sort: breakdownSort,
      breakdown_sort_direction: breakdownSortDirection,
    })
  }

  async function setBreakdownPage(page: number): Promise<void> {
    await navigateUsage({ ...appliedFilters, breakdown_page: page })
  }

  async function setBreakdownPageSize(pageSize: 20 | 50 | 100): Promise<void> {
    await navigateUsage({
      ...appliedFilters,
      breakdown_page: 1,
      breakdown_page_size: pageSize,
    })
  }

  async function setBreakdownSort(
    sort: UsageBreakdownSort,
    direction: UsageBreakdownSortDirection,
  ): Promise<void> {
    await navigateUsage({
      ...appliedFilters,
      breakdown_page: 1,
      breakdown_sort: sort,
      breakdown_sort_direction: direction,
    })
  }

  async function refresh(): Promise<void> {
    await Promise.all([
      usageQuery.refetch(),
      ...(!isAccessKey ? [groupsQuery.refetch(), channelsQuery.refetch()] : []),
    ])
  }

  useImperativeHandle(handleRef, () => ({ refresh }))

  return (
    <UsageTabContent
      groupId={appliedFilters.group_id}
      filters={appliedFilters}
      selfScoped={isAccessKey}
      filterBar={
        <UsageFilterBar
          draft={draft}
          errors={filterErrors}
          groups={groupsQuery.data ?? []}
          groupsFailed={groupsQuery.isError}
          selfScoped={isAccessKey}
          onFieldChange={updateDraftField}
          onApply={() => void applyFilters()}
          onReset={() => void resetFilters()}
          refreshPending={refreshPending}
          onRefresh={onRefresh}
        />
      }
      optionsFailed={!isAccessKey && (groupsQuery.isError || channelsQuery.isError)}
      t={t}
      loading={usageQuery.isPending || loading.initial || loading.transition}
      refreshing={usageRefreshing}
      error={usageQuery.isError}
      report={report}
      groups={groupsQuery.data ?? []}
      sort={breakdownSort}
      sortDirection={breakdownSortDirection}
      onPage={(page) => void setBreakdownPage(page)}
      onPageSize={(size) => void setBreakdownPageSize(size)}
      onSort={(sort, direction) => void setBreakdownSort(sort, direction)}
      onRetry={() => void usageQuery.refetch()}
    />
  )
}
