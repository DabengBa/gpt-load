import { Banner, Button, EmptyState, Pagination, Selector, Skeleton, TextInput, Icon, Text } from '@astryxdesign/core'
import { KeyRound, Plus, Search, TriangleAlert } from 'lucide-react'
import { useIntl } from 'react-intl'

import type { AccessKeyCollectionStatus } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../../app/i18n'
import { AccessKeyCollection } from '../access-keys/AccessKeyCollection'
import type { useAccessKeyPanel } from './use-access-key-panel'
import { statusFilterIds } from './status-filter-ids'
import { styles } from './parts/accessKeysPanelStyles'

type AccessKeysPanelModel = ReturnType<typeof useAccessKeyPanel>

interface AccessKeysCollectionContentProps {
  state: AccessKeysPanelModel
}

function CollectionBanners({ state }: AccessKeysCollectionContentProps) {
  const t = useT()
  const { accessKeysQuery, groupsQuery, channelsQuery, retryGroupCatalog } = state
  if (!accessKeysQuery.isError && !groupsQuery.isError && !channelsQuery.isError) return null
  return (
    <>
      {accessKeysQuery.isError && (
        <Text as="div" type="inherit" display="block" role="status">
          <Banner
            status="warning"
            title={t('accessKeys.stale')}
            endContent={
              <Button
                variant="secondary"
                size="sm"
                label={t('common.retry')}
                onClick={() => void accessKeysQuery.refetch()}
              />
            }
          />
        </Text>
      )}
      {(groupsQuery.isError || channelsQuery.isError) && (
        <Text as="div" type="inherit" display="block" role="status">
          <Banner
            status="warning"
            title={t('accessKeys.groupsStale')}
            endContent={
              <Button
                variant="secondary"
                size="sm"
                label={t('common.retry')}
                onClick={retryGroupCatalog}
              />
            }
          />
        </Text>
      )}
    </>
  )
}

function CollectionToolbar({ state }: AccessKeysCollectionContentProps) {
  const t = useT()
  const intl = useIntl()
  const {
    data,
    filters,
    hasFilterCriteria,
    searchDraft,
    setStatusFilter,
    onSearchChange,
    resetConditions,
  } = state
  const statusSummaryItems =
    data?.summary === undefined
      ? []
      : ([
          {
            value: undefined,
            id: 'accessKeys.collection.status.all' as MessageId,
            count: data.summary.total,
          },
          { value: 'active' as const, id: statusFilterIds.active, count: data.summary.active },
          {
            value: 'disabled' as const,
            id: statusFilterIds.disabled,
            count: data.summary.disabled,
          },
        ] as const)
  if (!data || data.summary.total === 0) return null
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.collectionToolbar}>
      <Text as="div" type="inherit" display="block"
        xstyle={styles.summaryStrip}
        role="group"
        aria-label={t('accessKeys.collection.summary.region')}
      >
        <Selector
          size="sm"
          variant="input"
          label={t('accessKeys.collection.summary.region')}
          isLabelHidden
          width="100%"
          options={statusSummaryItems.map((item) => ({
            value: item.value ?? 'all',
            label: `${t(item.id)} (${intl.formatNumber(item.count)})`,
          }))}
          value={filters.status ?? 'all'}
          onChange={(value) =>
            setStatusFilter(value === 'all' ? undefined : (value as AccessKeyCollectionStatus))
          }
        />
      </Text>
      <Text as="div" type="inherit" display="block"
        xstyle={styles.filterBar}
        role="group"
        aria-label={t('accessKeys.collection.filters.region')}
      >
        <Text as="div" type="inherit" display="block" xstyle={styles.filterField}>
          <TextInput
            size="sm"
            label={t('accessKeys.collection.filters.searchLabel')}
            isLabelHidden
            placeholder={t('accessKeys.collection.filters.searchPlaceholder')}
            startIcon={<Icon icon={Search} size="sm" />}
            value={searchDraft}
            hasClear
            onChange={onSearchChange}
          />
        </Text>
        {hasFilterCriteria && (
          <Text as="span" type="inherit" xstyle={styles.filterResult}>
            <Text as="span" type="inherit" aria-live="polite">
              {t('accessKeys.collection.result', {
                shown: intl.formatNumber(data.items.length),
                total: intl.formatNumber(data.pagination.total_items),
              })}
            </Text>
            <Button
              variant="ghost"
              size="sm"
              label={t('accessKeys.collection.filters.reset')}
              onClick={resetConditions}
            />
          </Text>
        )}
      </Text>
    </Text>
  )
}

function CollectionResults({ state }: AccessKeysCollectionContentProps) {
  const t = useT()
  const {
    collectionRef,
    collectionBusy,
    groupsQuery,
    data,
    collectionTransition,
    skeletonRows,
    hasFilterCriteria,
    lockedAccessKeyIDs,
    pendingStatusIDs,
    createKey,
    openKey,
    resetConditions,
    setPage,
    toggleStatus,
    handleDeleted,
    handleCostLimitsReset,
  } = state
  if (collectionTransition) {
    return (
      <Text as="div" type="inherit" display="block"
        xstyle={styles.skeletonGrid}
        role="status"
        aria-label={t('accessKeys.collection.loading')}
      >
        {Array.from({ length: skeletonRows }, (_, index) => (
          <Skeleton key={index} height={96} radius={2} />
        ))}
      </Text>
    )
  }
  if (!data) return null
  if (data.summary.total === 0) {
    return (
      <EmptyState
        title={t('accessKeys.emptyTitle')}
        description={t('accessKeys.emptyDescription')}
        icon={<Icon icon={KeyRound} size="md" />}
        actions={
          <Button
            data-access-key-create=""
            size="sm"
            icon={<Icon icon={Plus} size="sm" />}
            label={t('accessKeys.create')}
            onClick={createKey}
          />
        }
      />
    )
  }
  if (data.pagination.total_items === 0 && hasFilterCriteria) {
    return (
      <EmptyState
        title={t('accessKeys.collection.noResultsTitle')}
        description={t('accessKeys.collection.noResultsDescription')}
        icon={<Icon icon={Search} size="md" />}
        actions={
          <Button
            variant="secondary"
            size="sm"
            label={t('accessKeys.collection.filters.reset')}
            onClick={resetConditions}
          />
        }
      />
    )
  }
  if (data.items.length === 0) return null
  return (
    <>
      <AccessKeyCollection
        ref={collectionRef}
        accessKeys={data.items}
        groups={groupsQuery.data ?? []}
        total={data.summary.total}
        filteredTotal={data.pagination.total_items}
        page={data.pagination.page}
        pageSize={data.pagination.page_size}
        busyIds={pendingStatusIDs}
        lockedIds={lockedAccessKeyIDs}
        onOpen={openKey}
        onToggle={(accessKey) => void toggleStatus(accessKey)}
        onDeleted={(name) => void handleDeleted(name)}
        onReset={(name) => void handleCostLimitsReset(name)}
      />
      <Pagination
        page={data.pagination.page}
        totalItems={data.pagination.total_items}
        totalPages={data.pagination.total_pages}
        pageSize={data.pagination.page_size}
        onChange={setPage}
        isDisabled={collectionBusy}
        size="sm"
      />
    </>
  )
}

export function AccessKeysCollectionContent({ state }: AccessKeysCollectionContentProps) {
  const t = useT()
  const { accessKeysQuery, data, filters, initialLoading } = state

  if (accessKeysQuery.isPending || initialLoading) {
    return (
      <Text as="div" type="inherit" display="block"
        xstyle={styles.skeletonGrid}
        role="status"
        aria-label={t('accessKeys.collection.loading')}
      >
        {Array.from({ length: filters.page_size }, (_, index) => (
          <Skeleton key={index} height={96} radius={2} />
        ))}
      </Text>
    )
  }

  if (accessKeysQuery.isError && !data) {
    return (
      <Text as="div" type="inherit" display="block" role="alert">
        <EmptyState
          title={t('accessKeys.collection.errorTitle')}
          description={t('accessKeys.collection.errorDescription')}
          icon={<Icon icon={TriangleAlert} size="md" />}
          actions={
            <Button
              variant="secondary"
              size="sm"
              label={t('common.retry')}
              onClick={() => void accessKeysQuery.refetch()}
            />
          }
        />
      </Text>
    )
  }

  if (!data) return null

  return (
    <>
      <CollectionBanners state={state} />
      <CollectionToolbar state={state} />
      <CollectionResults state={state} />
    </>
  )
}
