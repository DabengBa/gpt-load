import * as stylex from '@stylexjs/stylex'
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'

/**
 * Astryx counterpart of classic `components/collection/LedgerRecordList.vue` —
 * the subgrid ledger table shell (native <table>, sticky-alignment header row,
 * horizontal scroll with accessible hint). The classic component exposes its
 * geometry through `--ledger-record-list-*` custom properties on the root;
 * the React version takes the same tunables as props and emits them as CSS
 * vars so consumers keep the exact grid contracts:
 *
 *   grid            → --ledger-record-list-grid (desktop columns)
 *   cardGrid        → --ledger-record-list-card-grid (≤860px card columns)
 *   recordMinHeight → --ledger-record-list-record-min-height
 *   recordPadding   → --ledger-record-list-record-padding
 *   columnGap       → --ledger-record-list-column-gap
 *
 * Rows are consumer-rendered `<tr>` children; the header slot takes native
 * `<th scope="col">` cells. Record/cell chrome (borders, min-height, hover,
 * mobile card frame) is provided by the companion `ledgerRecordStyles` export
 * — spread it on the row/cell elements.
 */

const narrow = '@media (max-width: 860px)'

const ledgerListStyles = stylex.create({
  list: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'var(--ledger-record-list-grid, minmax(0, 1fr))',
      [narrow]: 'minmax(0, 1fr)',
    },
    columnGap: 'var(--ledger-record-list-column-gap, 16px)',
    gap: { [narrow]: '10px' },
    overflowX: { default: 'auto', [narrow]: 'visible' },
    overflowY: 'hidden',
    borderBottomWidth: { default: '1px', [narrow]: 0 },
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-control)',
    paddingTop: { [narrow]: '10px' },
  },
  rowGroup: {
    display: 'contents',
  },

  header: {
    display: { default: 'grid', [narrow]: 'none' },
    gridColumn: '1 / -1',
    gridTemplateColumns: 'subgrid',
    alignItems: 'center',
    minHeight: '38px',
    paddingBlock: '8px',
  },
  headerCell: {
    justifySelf: 'stretch',
    textAlign: 'start',
  },
  varGrid: (value: string) => ({ '--ledger-record-list-grid': value }),
  varCardGrid: (value: string) => ({ '--ledger-record-list-card-grid': value }),
  varRecordMinHeight: (value: string) => ({ '--ledger-record-list-record-min-height': value }),
  varRecordPadding: (value: string) => ({ '--ledger-record-list-record-padding': value }),
  varColumnGap: (value: string) => ({ '--ledger-record-list-column-gap': value }),
})

export interface LedgerRecordListProps {
  label: string
  rowCount?: number
  scrollHint?: string
  /** Desktop grid template (maps to --ledger-record-list-grid). */
  grid?: string
  /** ≤860px card grid template (maps to --ledger-record-list-card-grid). */
  cardGrid?: string
  recordMinHeight?: string
  recordPadding?: string
  columnGap?: string
  header?: ReactNode
  headerXstyle?: stylex.StyleXStyles
  children?: ReactNode
}

export function LedgerRecordList({
  label,
  rowCount,
  scrollHint,
  grid,
  cardGrid,
  recordMinHeight,
  recordPadding,
  columnGap,
  header,
  headerXstyle,
  children,
}: LedgerRecordListProps) {
  const containerRef = useRef<HTMLTableElement | null>(null)
  const [overflowing, setOverflowing] = useState(false)
  const accessibleLabel = overflowing && scrollHint ? `${label} · ${scrollHint}` : label

  const updateOverflow = useCallback(() => {
    const element = containerRef.current
    setOverflowing(Boolean(element && element.scrollWidth > element.clientWidth + 1))
  }, [])

  // ResizeObserver fires once on observe() — no rAF fallback needed; the
  // window listener covers the non-RO path (same contract as classic).
  useEffect(() => {
    const element = containerRef.current
    const observer =
      typeof ResizeObserver === 'function' ? new ResizeObserver(updateOverflow) : undefined
    if (element) observer?.observe(element)
    if (observer === undefined) updateOverflow()
    window.addEventListener('resize', updateOverflow)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', updateOverflow)
    }
  }, [updateOverflow])

  // Classic re-measures on every child update (onUpdated) — a layout effect
  // keyed on children covers row/record churn.
  useEffect(() => {
    updateOverflow()
  })

  return (
    <table
      ref={containerRef}
      {...stylex.props(
        ledgerListStyles.list,
        grid !== undefined && ledgerListStyles.varGrid(grid),
        cardGrid !== undefined && ledgerListStyles.varCardGrid(cardGrid),
        recordMinHeight !== undefined && ledgerListStyles.varRecordMinHeight(recordMinHeight),
        recordPadding !== undefined && ledgerListStyles.varRecordPadding(recordPadding),
        columnGap !== undefined && ledgerListStyles.varColumnGap(columnGap),
      )}
      data-testid="ledger-record-list"
      data-app-table
      aria-label={accessibleLabel}
      aria-rowcount={rowCount}
      tabIndex={overflowing ? 0 : undefined}
    >
      {header != null && (
        <thead {...stylex.props(ledgerListStyles.rowGroup)}>
          <tr
            {...stylex.props(ledgerListStyles.header, headerXstyle)}
            data-testid="ledger-record-list__header"
            aria-rowindex={1}
          >
            {header}
          </tr>
        </thead>
      )}
      <tbody {...stylex.props(ledgerListStyles.rowGroup)}>{children}</tbody>
    </table>
  )
}
