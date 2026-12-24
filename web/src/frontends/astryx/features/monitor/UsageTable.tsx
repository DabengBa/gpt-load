import { Button, Table, type TableColumn, Text } from '@astryxdesign/core'
import type { TablePlugin } from '@astryxdesign/core/Table'
import * as stylex from '@stylexjs/stylex'
import { useCallback, useEffect, useId, useMemo, useState, type ReactNode } from 'react'
import type {
  UsageBreakdownSort,
  UsageBreakdownSortDirection,
} from '@shared/control/resources/usage'
import type { MessageId } from '@shared/i18n/message-ids'
import { useT } from '../../app/i18n'

type WrappedRow<Row> = {
  id: string
  __row: Row
} & Record<string, unknown>

const styles = stylex.create({
  // DataTable port (appearance="editorial"): a horizontal-scroll container
  // that gains tabindex/label/hint wiring only while it overflows.
  container: {
    maxWidth: '100%',
    overflowX: 'auto',
    overscrollBehaviorInline: 'contain',
  },
  table: {
    // Intrinsic columns keep translated labels and the active sort arrow intact;
    // the surrounding region scrolls instead of squeezing a wide report.
    width: 'max-content',
    minWidth: '100%',
    borderCollapse: 'collapse',
    fontSize: 'var(--text-button)',
    backgroundColor: 'var(--color-surface)',
  },
  srOnly: {
    position: 'absolute',
    width: 1,
    height: 1,
    overflow: 'hidden',
    clip: 'rect(0 0 0 0)',
    whiteSpace: 'nowrap',
  },
  headerRow: {
    backgroundColor: 'var(--color-surface-sunken)',
  },
  headCell: {
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-secondary)',
    fontFamily: 'var(--font-family-body)',
    fontSize: 'var(--text-label-size)',
    fontWeight: 'var(--font-weight-semibold)',
    letterSpacing: 'normal',
    textTransform: 'none',
    paddingTop: 8,
    paddingBottom: 8,
    paddingInlineStart: 0,
    paddingInlineEnd: 12,
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border)',
    lineHeight: 1.3,
    textAlign: 'left',
    verticalAlign: 'middle',
    whiteSpace: 'nowrap',
  },
  numericHeadCell: {
    textAlign: 'right',
    paddingInlineStart: 12,
    paddingInlineEnd: 12,
  },
  bodyRow: {
    backgroundColor: 'var(--color-surface)',
  },
  cell: {
    backgroundColor: 'inherit',
    paddingTop: 10,
    paddingBottom: 10,
    paddingInlineStart: 0,
    paddingInlineEnd: 12,
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    lineHeight: 1.3,
    textAlign: 'left',
    verticalAlign: 'middle',
    whiteSpace: 'nowrap',
  },
  numericCell: {
    textAlign: 'right',
    fontVariantNumeric: 'tabular-nums',
    paddingInlineStart: 12,
    paddingInlineEnd: 12,
  },
  primaryNumericCell: {
    fontWeight: 620,
  },
  // Editorial tables keep the outermost column flush with the container edge:
  // classic does it with :first-child/:last-child padding overrides, which
  // StyleX disallows, so first/last columns apply these by index.
  pinned: {
    position: 'sticky',
    insetInlineStart: 0,
    zIndex: 1,
    maxWidth: 'min(240px, 38vw)',
    overflowWrap: 'anywhere',
    whiteSpace: 'normal',
  },
  cellFirst: {
    paddingInlineStart: 0,
  },
  cellLast: {
    paddingInlineEnd: 0,
  },
  cellNoBorder: {
    borderBottomWidth: 0,
  },
  sort: {
    borderWidth: 0,
    // The astryx reset already applies `font: inherit` + `color: inherit` +
    // zero margin/padding to buttons (classic set font/padding manually).
    backgroundColor: 'transparent',
    cursor: 'pointer',
    letterSpacing: 'inherit',
    textAlign: 'inherit',
    textTransform: 'inherit',
    fontVariantNumeric: 'tabular-nums',
    color: {
      default: 'inherit',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-text)' },
      ':focus-visible': 'var(--color-text)',
    },
    textDecorationLine: {
      default: 'none',
      '@media (hover: hover)': { default: null, ':hover': 'underline' },
      ':focus-visible': 'underline',
    },
    textUnderlineOffset: {
      default: 3,
      '@media (hover: hover)': { default: null, ':hover': 3 },
      ':focus-visible': 3,
    },
  },
  identity: {
    maxWidth: 230,
    overflow: 'hidden',
    fontWeight: 620,
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
})

export interface UsageColumn<Row> {
  key: string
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
  const lastColumnIndex = visibleColumns.length - 1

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

  // DataTable overflow wiring: observe Table's scrollWrapper and inner table
  // (via ResizeObserver) plus window resize.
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
    const map = new Map<string, { col: UsageColumn<Row>; index: number; isNumeric: boolean }>()
    visibleColumns.forEach((col, index) => {
      const isNumeric = col.numeric ?? (col.key !== 'model' && col.key !== 'group')
      map.set(col.key, { col, index, isNumeric })
    })
    return map
  }, [visibleColumns])

  const tableColumns = useMemo<TableColumn<WrappedRow<Row>>[]>(
    () =>
      visibleColumns.map((column) => {
        const sortKey = column.sortKey
        return {
          key: column.key,
          header:
            sortKey !== undefined ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                label={t(column.labelId)}
                endContent={
                  sort === sortKey ? (
                    <Text as="span" type="inherit" aria-hidden="true">{sortDirection === 'desc' ? ' ↓' : ' ↑'}</Text>
                  ) : undefined
                }
                xstyle={styles.sort}
                onClick={() => setSort(sortKey)}
              />
            ) : (
              t(column.labelId)
            ),
          renderCell: (item) => column.cell(item.__row),
        }
      }),
    [setSort, sort, sortDirection, t, visibleColumns],
  )

  const lastRowIndex = wrappedRows.length - 1

  const appearance = useMemo<TablePlugin<WrappedRow<Row>>>(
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
          xstyle: [...scrollProps.xstyle, styles.container],
        }
      },
      transformTable: (tableProps) => ({
        ...tableProps,
        htmlProps: {
          ...tableProps.htmlProps,
          'data-app-table': '',
        } as typeof tableProps.htmlProps,
        xstyle: [...tableProps.xstyle, styles.table],
      }),
      transformHeaderRow: (rowProps) => ({
        ...rowProps,
        xstyle: [...rowProps.xstyle, styles.headerRow],
      }),
      transformHeaderCell: (cellProps, column) => {
        const meta = columnMetaByKey.get(column.key)
        if (!meta) return cellProps
        const { col, index, isNumeric } = meta
        return {
          ...cellProps,
          htmlProps: {
            ...cellProps.htmlProps,
            scope: 'col',
            ...(col.sortKey !== undefined ? { 'aria-sort': ariaSort(col.sortKey) } : undefined),
            ...(col.title !== undefined ? { title: col.title } : undefined),
          },
          xstyle: [
            ...cellProps.xstyle,
            styles.headCell,
            col.key === 'client_model' ? styles.pinned : undefined,
            isNumeric ? styles.numericHeadCell : undefined,
            !isNumeric && index === 0 ? styles.cellFirst : undefined,
            !isNumeric && index === lastColumnIndex ? styles.cellLast : undefined,
          ],
        }
      },
      transformBodyRow: (rowProps) => ({
        ...rowProps,
        xstyle: [...rowProps.xstyle, styles.bodyRow],
      }),
      transformBodyCell: (cellProps, column, item) => {
        const meta = columnMetaByKey.get(column.key)
        if (!meta) return cellProps
        const { col, index, isNumeric } = meta
        const isLastRow = wrappedRows[lastRowIndex]?.id === item.id
        return {
          ...cellProps,
          xstyle: [
            ...cellProps.xstyle,
            styles.cell,
            col.identity === true ? styles.identity : undefined,
            col.key === 'client_model' ? styles.pinned : undefined,
            isNumeric ? styles.numericCell : undefined,
            col.primary === true ? styles.primaryNumericCell : undefined,
            !isNumeric && index === 0 ? styles.cellFirst : undefined,
            !isNumeric && index === lastColumnIndex ? styles.cellLast : undefined,
            isLastRow ? styles.cellNoBorder : undefined,
          ],
        }
      },
    }),
    [
      ariaSort,
      caption,
      columnMetaByKey,
      lastColumnIndex,
      lastRowIndex,
      overflowing,
      scrollHint,
      scrollHintId,
      wrappedRows,
    ],
  )

  return (
    <>
      <Table<WrappedRow<Row>>
        data={wrappedRows}
        columns={tableColumns}
        density="compact"
        dividers="rows"
        aria-label={caption}
        plugins={{ appearance }}
      />
      <Text as="span" type="inherit" id={scrollHintId} xstyle={styles.srOnly}>
        {scrollHint}
      </Text>
    </>
  )
}
