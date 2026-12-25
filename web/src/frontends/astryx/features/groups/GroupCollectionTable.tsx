import {
  HStack,
  Icon,
  Table,
  Text,
  VStack,
  useTablePagination,
  useTableStickyColumns,
} from '@astryxdesign/core'
import { MoveHorizontal } from 'lucide-react'

import type { GroupCollectionItemDto, GroupCollectionPaginationDto } from '@shared/control/types'
import type { ChannelDto } from '@shared/control/resources/channels'

import { useT } from '../../app/i18n'
import { useMediaQuery } from '../../app/use-media-query'
import { useGroupCollectionColumns, type GroupRow } from './GroupCollectionTableCells'

export interface GroupCollectionTableProps {
  items: GroupCollectionItemDto[]
  pagination: GroupCollectionPaginationDto
  page: number
  channelsByID: Record<string, ChannelDto>
  optimisticEnabled: ReadonlyMap<number, boolean>
  togglingGroupIDs: ReadonlySet<number>
  copyingGroupIDs: ReadonlySet<number>
  onPageChange: (page: number) => void
  onPrefetchDetail: (groupId: number) => void
  onToggleEnabled: (group: GroupCollectionItemDto, next: boolean) => void
  onCopy: (group: GroupCollectionItemDto) => void
}

export function GroupCollectionTable({
  items,
  pagination,
  page,
  channelsByID,
  optimisticEnabled,
  togglingGroupIDs,
  copyingGroupIDs,
  onPageChange,
  onPrefetchDetail,
  onToggleEnabled,
  onCopy,
}: GroupCollectionTableProps) {
  const t = useT()
  const showScrollHint = useMediaQuery('(max-width: 1360px)')
  const narrowViewport = useMediaQuery('(max-width: 680px)')

  const paginationPlugin = useTablePagination<GroupRow>({
    page,
    onPageChange,
    totalItems: pagination.total_items,
    totalPages: pagination.total_pages,
    pageSize: pagination.page_size,
  })
  const stickyPlugin = useTableStickyColumns<GroupRow>({
    startKeys: ['group'],
    endKeys: narrowViewport ? [] : ['actions'],
  })

  const columns = useGroupCollectionColumns({
    channelsByID,
    optimisticEnabled,
    togglingGroupIDs,
    copyingGroupIDs,
    narrowViewport,
    onPrefetchDetail,
    onToggleEnabled,
    onCopy,
  })

  return (
    <VStack gap={1} paddingBlockStart={1} data-group-collection-table="">
      {showScrollHint && (
        <HStack align="center" gap={1.5}>
          <Icon icon={MoveHorizontal} size="sm" />
          <Text as="span" type="supporting" color="secondary">
            {t('groups.collection.scrollHint')}
          </Text>
        </HStack>
      )}
      <Table<GroupRow>
        data={items as GroupRow[]}
        columns={columns}
        density="compact"
        dividers="rows"
        hasHover
        textOverflow="truncate"
        aria-label={t('groups.collection.tableLabel')}
        rowIndexStart={(pagination.page - 1) * pagination.page_size + 1}
        rowCount={pagination.total_items}
        plugins={{
          pagination: paginationPlugin,
          sticky: stickyPlugin,
        }}
      />
    </VStack>
  )
}
