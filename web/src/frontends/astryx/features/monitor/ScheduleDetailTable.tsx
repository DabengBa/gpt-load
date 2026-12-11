import * as stylex from '@stylexjs/stylex'
import type { JSX } from 'react'
import { styles } from './parts/schedulePanelDetailStyles'
import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'
import { rowKey } from './schedule-detail-model'
import { ScheduleTableHeader } from './ScheduleTableHeader'
import { ScheduleRow, type ScheduleRowConfig } from './ScheduleDetailRow'

export function ScheduleDetailTable({
  config,
  rows,
  scheduleTableRef,
}: {
  config: ScheduleRowConfig
  rows: SchedulePanelDetailViewProps['rows']
  scheduleTableRef: SchedulePanelDetailViewProps['scheduleTableRef']
}): JSX.Element {
  const { t, text } = config
  return (
    <>
      {rows.length === 0 ? (
        <div {...stylex.props(styles.empty)} role="status">
          {text('noEntries')}
        </div>
      ) : (
        <div ref={scheduleTableRef} {...stylex.props(styles.tableWrap)}>
          <div
            role="table"
            data-app-table
            aria-label={text('title')}
            data-schedule-candidates
            {...stylex.props(styles.table)}
          >
            <ScheduleTableHeader text={text} t={t} />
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
          </div>
        </div>
      )}
    </>
  )
}
