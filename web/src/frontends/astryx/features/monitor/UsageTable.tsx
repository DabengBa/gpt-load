import {
  Button,
  Table,
  Text,
  pixel,
  useTableStickyColumns,
  type TableColumn,
} from '@astryxdesign/core'
import type { TablePlugin } from '@astryxdesign/core/Table'
import { useCallback, useEffect, useId, useMemo, useState, type ReactNode } from 'react'
import type {
  UsageBreakdownSort,
  UsageBreakdownSortDirection,
} from '@shared/control/resources/usage'
import type { MessageId } from '@shared/i18n/message-ids'
import { useMediaQuery } from '../../app/use-media-query'
import { useT } from '../../app/i18n'

type WrappedRow<Row> = {
  id: string
  __row: Row
} & Record<string, unknown>

export interface UsageColumn<Row> {
  key: string
  minWidth?: number
  labelId: MessageId
  sortKey?: UsageBreakdownSort
  identity?: boolean
  numeric?: boolean
  primary?: boolean
  title?: string
  cell: (row: Row) => ReactNode
}

export function UsageTable<Row>({
  caption,
  rows,
  visibleColumns,
  rowKey,
  sort,
  sortDirection,
  onSort,
}: {
  caption: string
  rows: Row[]
  visibleColumns: UsageColumn<Row>[]
  rowKey: (row: Row) => string
  sort?: UsageBreakdownSort
  sortDirection?: UsageBreakdownSortDirection
  onSort: (key: UsageBreakdownSort, direction: UsageBreakdownSortDirection) => void
}) {
  const t = useT()
  const narrow = useMediaQuery('(max-width: 680px)')

  const setSort = useCallback(
    (key: UsageBreakdownSort): void => {
      const direction =
        sort === key
          ? sortDirection === 'asc'
            ? 'desc'
            : 'asc'
          : key === 'client_model'
            ? 'asc'
            : 'desc'
      onSort(key, direction)
    },
    [onSort, sort, sortDirection],
  )

  const ariaSort = useCallback(
    (key: UsageBreakdownSort): 'ascending' | 'descending' | 'none' =>
      sort === key ? (sortDirection === 'asc' ? 'ascending' : 'descending') : 'none',
    [sort, sortDirection],
  )

  const [scrollNode, setScrollNode] = useState<HTMLDivElement | null>(null)
  const [overflowing, setOverflowing] = useState(false)
  useEffect(() => {
    if (scrollNode === null) return
    const update = (): void => {
      setOverflowing(scrollNode.scrollWidth > scrollNode.clientWidth + 1)
    }
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(update) : undefined
    observer?.observe(scrollNode)
    const table = scrollNode.querySelector('table')
    if (table !== null) observer?.observe(table)
    const fallbackFrame = observer === undefined ? requestAnimationFrame(update) : undefined
    window.addEventListener('resize', update)
    return () => {
      observer?.disconnect()
      if (fallbackFrame !== undefined) cancelAnimationFrame(fallbackFrame)
      window.removeEventListener('resize', update)
    }
  }, [scrollNode, rows.length, visibleColumns.length])

  const scrollHint = t('monitor.scrollHint')
  const identity = useId().replace(/[^a-zA-Z0-9_-]/g, '-')
  const scrollHintId = `data-table-${identity}-scroll-hint`

  const wrappedRows = useMemo<WrappedRow<Row>[]>(
    () => rows.map((row) => ({ id: rowKey(row), __row: row })),
    [rowKey, rows],
  )

  const columnMetaByKey = useMemo(() => {
    const map = new Map<string, UsageColumn<Row>>()
    visibleColumns.forEach((col) => {
      map.set(col.key, col)
    })
    return map
  }, [visibleColumns])

  const tableColumns = useMemo<TableColumn<WrappedRow<Row>>[]>(
    () =>
      visibleColumns.map((column) => {
        const sortKey = column.sortKey
        const isNumeric = column.numeric ?? (column.key !== 'model' && column.key !== 'group')
        return {
          key: column.key,
          width: pixel(column.minWidth ?? (column.identity ? 184 : 112)),
          align: isNumeric ? 'end' : 'start',
          header:
            sortKey !== undefined ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                label={t(column.labelId)}
                endContent={
                  sort === sortKey ? (
                    <Text as="span" type="inherit" aria-hidden="true">
                      {sortDirection === 'desc' ? ' ↓' : ' ↑'}
                    </Text>
                  ) : undefined
                }
                onClick={() => setSort(sortKey)}
              />
            ) : (
              t(column.labelId)
            ),
          renderCell: (item) => {
            const value = column.cell(item.__row)
            if (column.identity === true || column.primary === true) {
              return (
                <Text as="span" weight="semibold">
                  {value}
                </Text>
              )
            }
            return value
          },
        }
      }),
    [setSort, sort, sortDirection, t, visibleColumns],
  )

  const stickyColumns = useTableStickyColumns<WrappedRow<Row>>({
    startKeys:
      !narrow && visibleColumns.some((c) => c.key === 'route')
        ? ['route']
        : !narrow && visibleColumns.some((c) => c.key === 'client_model')
          ? ['client_model']
          : [],
  })

  const a11yPlugin = useMemo<TablePlugin<WrappedRow<Row>>>(
    () => ({
      rowModel: 'flat',
      transformScrollWrapper: (scrollProps) => {
        const existingRef = scrollProps.htmlProps.ref
        return {
          ...scrollProps,
          htmlProps: {
            ...scrollProps.htmlProps,
            ref: (node: HTMLDivElement | null) => {
              setScrollNode(node)
              if (typeof existingRef === 'function') {
                existingRef(node)
              } else if (existingRef && 'current' in existingRef) {
                ;(existingRef as { current: HTMLDivElement | null }).current = node
              }
            },
            'data-table-scroll': '',
            tabIndex: overflowing ? 0 : undefined,
            'aria-label': overflowing ? caption : undefined,
            'aria-describedby': overflowing && scrollHint !== '' ? scrollHintId : undefined,
          } as typeof scrollProps.htmlProps,
        }
      },
      transformHeaderCell: (cellProps, column) => {
        const col = columnMetaByKey.get(column.key)
        if (!col) return cellProps
        return {
          ...cellProps,
          htmlProps: {
            ...cellProps.htmlProps,
            scope: 'col',
            ...(col.sortKey !== undefined ? { 'aria-sort': ariaSort(col.sortKey) } : undefined),
            ...(col.title !== undefined ? { title: col.title } : undefined),
          },
        }
      },
    }),
    [ariaSort, caption, columnMetaByKey, overflowing, scrollHint, scrollHintId],
  )

  return (
    <>
      {overflowing && (
        <Text id={scrollHintId} as="p" type="supporting" color="secondary">
          {scrollHint}
        </Text>
      )}
      <Table<WrappedRow<Row>>
        data={wrappedRows}
        columns={tableColumns}
        density="compact"
        dividers="rows"
        hasHover
        aria-label={caption}
        plugins={{ stickyColumns, a11yPlugin }}
      />
    </>
  )
}
