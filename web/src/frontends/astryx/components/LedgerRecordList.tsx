import { Table } from '@astryxdesign/core'
import { TableBody, TableHeader, TableRow } from '@astryxdesign/core/Table'
import * as stylex from '@stylexjs/stylex'
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { ledgerListVars } from './ledger-record.stylex'

/**
 * Astryx counterpart of classic `components/collection/LedgerRecordList.vue` —
 * the subgrid ledger table shell (Astryx Table in children mode, sticky-alignment
 * header row, horizontal scroll with accessible hint).
 */

const narrow = '@media (max-width: 860px)'

const ledgerListStyles = stylex.create({
  list: {
    display: 'grid',
    gridTemplateColumns: {
      default: ledgerListVars.grid,
      [narrow]: 'minmax(0, 1fr)',
    },
    columnGap: ledgerListVars.columnGap,
    rowGap: { default: null, [narrow]: '10px' },
    overflowX: { default: 'auto', [narrow]: 'visible' },
    overflowY: 'hidden',
    borderBottomWidth: { default: '1px', [narrow]: 0 },
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-control)',
    paddingTop: { default: null, [narrow]: '10px' },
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
  varGrid: (value: string) => ({ [ledgerListVars.grid]: value }),
  varCardGrid: (value: string) => ({ [ledgerListVars.cardGrid]: value }),
  varRecordMinHeight: (value: string) => ({ [ledgerListVars.recordMinHeight]: value }),
  varRecordPadding: (value: string) => ({ [ledgerListVars.recordPadding]: value }),
  varColumnGap: (value: string) => ({ [ledgerListVars.columnGap]: value }),
})

export interface LedgerRecordListProps {
  label: string
  rowCount?: number
  scrollHint?: string
  /** Desktop grid template (maps to ledgerListVars.grid). */
  grid?: string
  /** ≤860px card grid template (maps to ledgerListVars.cardGrid). */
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

  useEffect(() => {
    updateOverflow()
  })

  return (
    <Table
      ref={containerRef}
      density="compact"
      dividers="none"
      xstyle={[
        ledgerListStyles.list,
        grid !== undefined && ledgerListStyles.varGrid(grid),
        cardGrid !== undefined && ledgerListStyles.varCardGrid(cardGrid),
        recordMinHeight !== undefined && ledgerListStyles.varRecordMinHeight(recordMinHeight),
        recordPadding !== undefined && ledgerListStyles.varRecordPadding(recordPadding),
        columnGap !== undefined && ledgerListStyles.varColumnGap(columnGap),
      ]}
      data-testid="ledger-record-list"
      data-app-table=""
      aria-label={accessibleLabel}
      aria-rowcount={rowCount}
      tabIndex={overflowing ? 0 : undefined}
    >
      {header != null && (
        <TableHeader xstyle={ledgerListStyles.rowGroup}>
          <TableRow
            isHeaderRow
            xstyle={[ledgerListStyles.header, headerXstyle]}
            data-testid="ledger-record-list__header"
            aria-rowindex={1}
          >
            {header}
          </TableRow>
        </TableHeader>
      )}
      <TableBody xstyle={ledgerListStyles.rowGroup}>{children}</TableBody>
    </Table>
  )
}
