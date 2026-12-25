import { EmptyState, Table, Text, VStack } from '@astryxdesign/core'
import { TableBody, type TablePlugin } from '@astryxdesign/core/Table'
import { useMemo, type JSX, type RefObject } from 'react'
import { useMediaQuery } from '../../app/use-media-query'
import { rowKey } from './schedule-detail-model'
import { ScheduleTableHeader } from './ScheduleTableHeader'
import { ScheduleRow, type ScheduleRowProps } from './ScheduleDetailRow'
import type { ScheduleRowConfig } from './schedule-detail-row-model'

export function ScheduleDetailTable({
  config,
  rows,
  scheduleTableRef,
}: {
  config: ScheduleRowConfig
  rows: {
    group: ScheduleRowProps['group']
    entry: ScheduleRowProps['entry']
  }[]
  scheduleTableRef: RefObject<HTMLDivElement | null>
}): JSX.Element {
  const { t, text } = config
  const narrow = useMediaQuery('(max-width: 860px)')
  const scrollWrapperPlugin = useMemo<TablePlugin<Record<string, unknown>>>(
    () => ({
      transformScrollWrapper: (scrollProps) => {
        const existingRef = scrollProps.htmlProps.ref
        return {
          ...scrollProps,
          htmlProps: {
            ...scrollProps.htmlProps,
            'data-schedule-table-wrap': '',
            ref: (node: HTMLDivElement | null) => {
              scheduleTableRef.current = node
              if (typeof existingRef === 'function') {
                existingRef(node)
              } else if (existingRef && 'current' in existingRef) {
                ;(existingRef as { current: HTMLDivElement | null }).current = node
              }
            },
          } as typeof scrollProps.htmlProps,
        }
      },
    }),
    [scheduleTableRef],
  )
  if (rows.length === 0) {
    return (
      <VStack ref={scheduleTableRef} data-schedule-table-wrap="" role="status">
        <EmptyState title={text('noEntries')} />
      </VStack>
    )
  }
  return (
    <>
      {narrow && (
        <Text as="p" type="supporting" color="secondary">
          {t('monitor.scrollHint')}
        </Text>
      )}
      <Table
        density="compact"
        dividers="rows"
        plugins={{ scrollWrapper: scrollWrapperPlugin }}
        aria-label={text('title')}
        data-schedule-candidates=""
      >
        <ScheduleTableHeader text={text} t={t} />
        <TableBody>
          {rows.map(({ group, entry }, index) => (
            <ScheduleRow
              key={rowKey(group.group_id, entry.entry_id)}
              group={group}
              entry={entry}
              index={index}
              showPriority={index === 0 || rows[index - 1]?.entry.priority !== entry.priority}
              config={config}
            />
          ))}
        </TableBody>
      </Table>
    </>
  )
}
