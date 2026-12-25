import { EmptyState, Table, Text, VStack } from '@astryxdesign/core'
import { TableBody, type TablePlugin } from '@astryxdesign/core/Table'
import { useMemo, type JSX, type RefObject } from 'react'
import { useMediaQuery } from '../../app/use-media-query'
import { rowKey } from './schedule-detail-model'
import { ScheduleTableHeader } from './ScheduleTableHeader'
import { ScheduleRow, type ScheduleRowProps, type ScheduleTierSummary } from './ScheduleDetailRow'
import type { ScheduleRowConfig } from './schedule-detail-row-model'

function buildTierSummaries(
  rows: { group: ScheduleRowProps['group']; entry: ScheduleRowProps['entry'] }[],
  config: ScheduleRowConfig,
): Map<number, ScheduleTierSummary> {
  const byTier = new Map<
    number,
    { count: number; activeWeight: number; totalRequests: number; seenGroups: Set<number> }
  >()
  for (const { group, entry } of rows) {
    let tier = byTier.get(entry.priority)
    if (tier === undefined) {
      tier = { count: 0, activeWeight: 0, totalRequests: 0, seenGroups: new Set<number>() }
      byTier.set(entry.priority, tier)
    }
    tier.count += 1
    if (group.enabled && config.entryEnabled(group.group_id, entry)) {
      const rawWeight = config.inputValue(group.group_id, entry, 'weight')
      const numericWeight = /^\d+$/.test(rawWeight) ? Number(rawWeight) : entry.weight
      tier.activeWeight += numericWeight
    }
    if (!tier.seenGroups.has(group.group_id)) {
      tier.seenGroups.add(group.group_id)
      tier.totalRequests += group.request_count
    }
  }
  const sortedPriorities = [...byTier.keys()].sort((a, b) => a - b)
  const result = new Map<number, ScheduleTierSummary>()
  sortedPriorities.forEach((prio, rank) => {
    const info = byTier.get(prio)!
    result.set(prio, {
      count: info.count,
      activeWeight: info.activeWeight,
      totalRequests: info.totalRequests,
      rank,
    })
  })
  return result
}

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
  const tierSummaries = buildTierSummaries(rows, config)

  if (rows.length === 0) {
    return (
      <VStack ref={scheduleTableRef} data-schedule-table-wrap="" role="status">
        <EmptyState title={text('noEntries')} />
      </VStack>
    )
  }
  return (
    <VStack data-schedule-table-shell="">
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
              tierSummary={tierSummaries.get(entry.priority)}
              config={config}
            />
          ))}
        </TableBody>
      </Table>
    </VStack>
  )
}
