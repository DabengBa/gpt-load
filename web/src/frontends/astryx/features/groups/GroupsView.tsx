import { Stack } from '@astryxdesign/core'

import type { MessageId } from '@shared/i18n/message-ids'

import type { GroupCollectionSort } from '@shared/control/types'

import { useT } from '../../app/i18n'
import { ContentPanel } from '../../components/ContentPanel'
import { GroupCollectionHeader } from './GroupCollectionHeader'
import {
  GroupCollectionEmpty,
  GroupCollectionError,
  GroupCollectionSkeleton,
  GroupCollectionStaleBanner,
} from './GroupCollectionStates'
import { GroupCollectionSummary } from './GroupCollectionSummary'
import { GroupCollectionTable } from './GroupCollectionTable'
import { GroupCollectionToolbar, type GroupSortOption } from './GroupCollectionToolbar'
import { useGroupCollection, type GroupCollectionController } from './use-group-collection'

// The server sort enum is directionless (see ADR-0001 read model): each named
// sort implies its own direction. Column sort keys map onto that enum; a
// direction change on an already-active column snaps back to the default.

const sortOptions: readonly GroupCollectionSort[] = ['recent', 'status', 'name', 'created']

const sortLabelIds: Record<GroupCollectionSort, MessageId> = {
  recent: 'groups.collection.sort.recent',
  status: 'groups.collection.sort.status',
  name: 'groups.collection.sort.name',
  created: 'groups.collection.sort.created',
}

type CollectionBodyProps = {
  collection: GroupCollectionController
  data: NonNullable<GroupCollectionController['data']>
  sortSelectOptions: GroupSortOption[]
  showNoResults: boolean
  onRetry: () => void
}

function CollectionBody({
  collection,
  data,
  sortSelectOptions,
  showNoResults,
  onRetry,
}: CollectionBodyProps) {
  if (collection.groupsQuery.isError) {
    return <GroupCollectionStaleBanner onRetry={onRetry} />
  }
  if (data.summary.total > 0) {
    return (
      <GroupCollectionToolbar
        searchDraft={collection.searchDraft}
        sort={collection.filters.sort}
        sortOptions={sortSelectOptions}
        itemsShown={data.items}
        totalItems={data.pagination.total_items}
        showResult={
          collection.hasFilterCriteria ||
          data.pagination.total_pages > 1 ||
          data.pagination.page > 1 ||
          data.items.length !== data.pagination.total_items
        }
        hasChangedConditions={collection.hasChangedConditions && !showNoResults}
        onSearchChange={collection.onSearchChange}
        onSortChange={collection.setSort}
        onReset={collection.resetConditions}
      />
    )
  }
  return null
}

type CollectionContentProps = {
  collection: GroupCollectionController
  data: NonNullable<GroupCollectionController['data']>
  sortSelectOptions: GroupSortOption[]
  showNoResults: boolean
}

function CollectionContent({
  collection,
  data,
  sortSelectOptions,
  showNoResults,
}: CollectionContentProps) {
  const retry = () => void collection.groupsQuery.refetch()
  return (
    <Stack direction="vertical" gap={3}>
      <CollectionBody
        collection={collection}
        data={data}
        sortSelectOptions={sortSelectOptions}
        showNoResults={showNoResults}
        onRetry={retry}
      />
      {collection.collectionTransition ? (
        <GroupCollectionSkeleton rows={Math.min(collection.skeletonRows, 8)} height={52} />
      ) : data.summary.total === 0 ? (
        <GroupCollectionEmpty variant="empty" onReset={collection.resetConditions} />
      ) : showNoResults ? (
        <GroupCollectionEmpty variant="noResults" onReset={collection.resetConditions} />
      ) : data.items.length > 0 ? (
        <GroupCollectionTable
          items={data.items}
          pagination={data.pagination}
          page={collection.filters.page}
          channelsByID={collection.channelsByID}
          optimisticEnabled={collection.optimisticEnabled}
          togglingGroupIDs={collection.togglingGroupIDs}
          copyingGroupIDs={collection.copyingGroupIDs}
          onPageChange={collection.setPage}
          onPrefetchDetail={collection.prefetchGroupSummary}
          onToggleEnabled={collection.toggleGroupEnabled}
          onCopy={collection.copyGroupRecord}
        />
      ) : null}
    </Stack>
  )
}

/**
 * Composition root for the group collection: the hook owns data, routing and
 * mutations, the children own layout. Nothing here decides what a group is.
 */
export function GroupsView() {
  const t = useT()
  const collection = useGroupCollection()
  const data = collection.data
  const showNoResults =
    !collection.collectionTransition &&
    data !== undefined &&
    data.summary.total > 0 &&
    data.pagination.total_items === 0 &&
    collection.hasFilterCriteria

  const sortSelectOptions: GroupSortOption[] = sortOptions.map((sort) => ({
    value: sort,
    label: t(sortLabelIds[sort]),
  }))

  return (
    <Stack as="section" direction="vertical" gap={3} padding={4} aria-labelledby="groups-title">
      <Stack direction="vertical" aria-busy={collection.collectionBusy || undefined}>
        <ContentPanel>
          <Stack direction="vertical" gap={3}>
            <GroupCollectionHeader
              refreshing={collection.groupsQuery.isFetching}
              refreshingLabel={
                collection.collectionRefreshing ? t('groups.collection.loading') : ''
              }
              onRefresh={() => void collection.groupsQuery.refetch()}
            >
              {data !== undefined && data.summary.total > 0 && (
                <GroupCollectionSummary
                  items={collection.summaryItems}
                  status={collection.filters.status}
                  onSelect={collection.setStatus}
                />
              )}
            </GroupCollectionHeader>
            {collection.groupsQuery.isPending || collection.initialLoading ? (
              <GroupCollectionSkeleton rows={8} height={68} />
            ) : collection.groupsQuery.isError && !data ? (
              <GroupCollectionError onRetry={() => void collection.groupsQuery.refetch()} />
            ) : data !== undefined ? (
              <CollectionContent
                collection={collection}
                data={data}
                sortSelectOptions={sortSelectOptions}
                showNoResults={showNoResults}
              />
            ) : null}
          </Stack>
        </ContentPanel>
      </Stack>
    </Stack>
  )
}
