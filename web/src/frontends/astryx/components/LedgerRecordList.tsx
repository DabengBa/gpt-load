import { Table } from '@astryxdesign/core'
import { TableBody, TableHeader, TableRow } from '@astryxdesign/core/Table'
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'

/**
 * Native Astryx Table shell (children mode) with accessible horizontal scroll hint.
 */
export interface LedgerRecordListProps {
  label: string
  rowCount?: number
  scrollHint?: string
  header?: ReactNode
  children?: ReactNode
}

export function LedgerRecordList({
  label,
  rowCount,
  scrollHint,
  header,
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
      dividers="rows"
      data-testid="ledger-record-list"
      aria-label={accessibleLabel}
      aria-rowcount={rowCount}
      tabIndex={overflowing ? 0 : undefined}
    >
      {header != null && (
        <TableHeader>
          <TableRow isHeaderRow data-testid="ledger-record-list__header" aria-rowindex={1}>
            {header}
          </TableRow>
        </TableHeader>
      )}
      <TableBody>{children}</TableBody>
    </Table>
  )
}
