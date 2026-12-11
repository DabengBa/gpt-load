import { useQuery } from '@tanstack/react-query'

import { accessKeyCollectionQueryOptions } from '@shared/control/resources/access-keys'
import { channelsQueryOptions } from '@shared/control/resources/channels'
import { groupOptionsQueryOptions } from '@shared/control/resources/groups'
import type { AccessKeyCollectionFilters } from '@shared/control/types'
import type { GroupCatalogState } from '@shared/domain/access-keys/access-key-scope'

import { useCollectionLoading } from '../../app/collection-loading'

interface AccessKeyCollectionQueriesInputs {
  apiClient: Parameters<typeof accessKeyCollectionQueryOptions>[0]
  filters: AccessKeyCollectionFilters
}

export function useAccessKeyCollectionQueries({
  apiClient,
  filters,
}: AccessKeyCollectionQueriesInputs) {
  const accessKeysQuery = useQuery(accessKeyCollectionQueryOptions(apiClient, filters))
  const groupsQuery = useQuery(groupOptionsQueryOptions(apiClient))
  const channelsQuery = useQuery(channelsQueryOptions(apiClient, ''))
  const data = accessKeysQuery.data
  const collectionBusy = data !== undefined && accessKeysQuery.isFetching
  const {
    initial: initialLoading,
    transition: collectionTransition,
    refreshing: collectionRefreshing,
    rows: skeletonRows,
  } = useCollectionLoading(
    {
      pending: accessKeysQuery.isPending,
      placeholder: accessKeysQuery.isPlaceholderData,
      fetching: accessKeysQuery.isFetching,
      hasData: data !== undefined,
      itemCount: data?.items.length ?? 0,
    },
    { fallbackRows: 20 },
  )
  const pageRefreshing =
    collectionRefreshing ||
    (groupsQuery.data !== undefined && groupsQuery.isFetching) ||
    (channelsQuery.data !== undefined && channelsQuery.isFetching)
  const hasFilterCriteria = filters.q !== undefined || filters.status !== undefined
  const groupCatalogState: GroupCatalogState =
    groupsQuery.isError || channelsQuery.isError
      ? groupsQuery.data && channelsQuery.data
        ? 'stale'
        : 'error'
      : groupsQuery.isPending || channelsQuery.isPending
        ? 'loading'
        : 'ready'

  function retryGroupCatalog(): void {
    void Promise.allSettled([groupsQuery.refetch(), channelsQuery.refetch()])
  }

  return {
    accessKeysQuery,
    groupsQuery,
    channelsQuery,
    data,
    collectionBusy,
    initialLoading,
    collectionTransition,
    skeletonRows,
    pageRefreshing,
    hasFilterCriteria,
    groupCatalogState,
    retryGroupCatalog,
  }
}
