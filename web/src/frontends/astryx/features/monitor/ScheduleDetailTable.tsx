import * as stylex from '@stylexjs/stylex'
import type { JSX, RefObject } from 'react'
import { styles } from './parts/schedulePanelDetailStyles'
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
  return (
    <>
      <div ref={scheduleTableRef} {...stylex.props(styles.tableWrap)}>
        {rows.length === 0 ? (
          <div {...stylex.props(styles.empty)} role="status">
            {text('noEntries')}
          </div>
        ) : (
          <table
            {...stylex.props(styles.table, styles.tableNative)}
            data-app-table
            aria-label={text('title')}
            data-schedule-candidates
          >
            <ScheduleTableHeader text={text} t={t} />
            <tbody {...stylex.props(styles.rowGroup)}>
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
            </tbody>
          </table>
        )}
      </div>
    </>
  )
}
