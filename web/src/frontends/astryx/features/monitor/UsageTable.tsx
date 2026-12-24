import { Button } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import type {
  UsageBreakdownSort,
  UsageBreakdownSortDirection,
} from '@shared/control/resources/usage'
import type { MessageId } from '@shared/i18n/message-ids'
import { useT } from '../../app/i18n'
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
  },
  srOnly: {
    position: 'absolute',
    width: 1,
    height: 1,
    overflow: 'hidden',
    clip: 'rect(0 0 0 0)',
    whiteSpace: 'nowrap',
  },
  headCell: {
    paddingTop: 8,
    paddingBottom: 8,
    paddingInlineStart: 0,
    paddingInlineEnd: 12,
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',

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
  cell: {
    paddingTop: 10,
    paddingBottom: 10,
    paddingInlineStart: 0,
    paddingInlineEnd: 12,
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    lineHeight: 1.3,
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
  cell(row: Row): ReactNode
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
  rowKey(row: Row): string
  sort?: UsageBreakdownSort
  sortDirection?: UsageBreakdownSortDirection
  onSort(key: UsageBreakdownSort, direction: UsageBreakdownSortDirection): void
}) {
  const t = useT()
  const lastColumnIndex = visibleColumns.length - 1

  function setSort(key: UsageBreakdownSort): void {
    const direction =
      sort === key
        ? sortDirection === 'asc'
          ? 'desc'
          : 'asc'
        : key === 'client_model'
          ? 'asc'
          : 'desc'
    onSort(key, direction)
  }

  function ariaSort(key: UsageBreakdownSort): 'ascending' | 'descending' | 'none' {
    return sort === key ? (sortDirection === 'asc' ? 'ascending' : 'descending') : 'none'
  }

  // DataTable overflow wiring: the classic measured on mount, on table resize,
  // and on window resize. ResizeObserver on both the container and the table
  // reproduces all three (it fires once on observe for the mount measure).
  const containerRef = useRef<HTMLDivElement | null>(null)
  const tableRef = useRef<HTMLTableElement | null>(null)
  const [overflowing, setOverflowing] = useState(false)
  useEffect(() => {
    const container = containerRef.current
    if (container === null) return
    const update = (): void => {
      setOverflowing(container.scrollWidth > container.clientWidth + 1)
    }
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(update) : undefined
    observer?.observe(container)
    const table = tableRef.current
    if (table !== null) observer?.observe(table)
    const fallbackFrame = observer === undefined ? requestAnimationFrame(update) : undefined
    window.addEventListener('resize', update)
    return () => {
      observer?.disconnect()
      if (fallbackFrame !== undefined) cancelAnimationFrame(fallbackFrame)
      window.removeEventListener('resize', update)
    }
  }, [])

  const scrollHint = t('monitor.scrollHint')
  const identity = useId().replace(/[^a-zA-Z0-9_-]/g, '-')
  const scrollHintId = `data-table-${identity}-scroll-hint`

  return (
    <div
      ref={containerRef}
      {...stylex.props(styles.container)}
      data-table-scroll
      tabIndex={overflowing ? 0 : undefined}
      aria-label={overflowing ? caption : undefined}
      aria-describedby={overflowing && scrollHint !== '' ? scrollHintId : undefined}
    >
      <table ref={tableRef} data-app-table {...stylex.props(styles.table)}>
        <caption {...stylex.props(styles.srOnly)}>{caption}</caption>
        <thead>
          <tr>
            {visibleColumns.map((column, columnIndex) => {
              const sortKey = column.sortKey
              const isNumeric = column.numeric ?? (column.key !== 'model' && column.key !== 'group')
              return (
                <th
                  key={column.key}
                  scope="col"
                  aria-sort={sortKey !== undefined ? ariaSort(sortKey) : undefined}
                  title={column.title}
                  {...stylex.props(
                    styles.headCell,
                    column.key === 'client_model' && styles.pinned,
                    isNumeric && styles.numericHeadCell,
                    !isNumeric && columnIndex === 0 && styles.cellFirst,
                    !isNumeric && columnIndex === lastColumnIndex && styles.cellLast,
                  )}
                >
                  {sortKey !== undefined ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      label={t(column.labelId)}
                      endContent={
                        sort === sortKey ? (
                          <span aria-hidden="true">{sortDirection === 'desc' ? ' ↓' : ' ↑'}</span>
                        ) : undefined
                      }
                      xstyle={styles.sort}
                      onClick={() => setSort(sortKey)}
                    />
                  ) : (
                    t(column.labelId)
                  )}
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={rowKey(row)}>
              {visibleColumns.map((column, columnIndex) => (
                <td
                  key={column.key}
                  {...stylex.props(
                    styles.cell,
                    column.identity === true && styles.identity,
                    column.key === 'client_model' && styles.pinned,
                    (column.numeric ?? (column.key !== 'model' && column.key !== 'group')) &&
                      styles.numericCell,
                    column.primary === true && styles.primaryNumericCell,
                    !(column.numeric ?? (column.key !== 'model' && column.key !== 'group')) &&
                      columnIndex === 0 &&
                      styles.cellFirst,
                    !(column.numeric ?? (column.key !== 'model' && column.key !== 'group')) &&
                      columnIndex === lastColumnIndex &&
                      styles.cellLast,
                    rowIndex === rows.length - 1 && styles.cellNoBorder,
                  )}
                >
                  {column.cell(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <span id={scrollHintId} {...stylex.props(styles.srOnly)}>
        {scrollHint}
      </span>
    </div>
  )
}
