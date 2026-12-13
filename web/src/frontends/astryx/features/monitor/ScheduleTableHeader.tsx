import * as stylex from '@stylexjs/stylex'
import { useT } from '../../app/i18n'
import type { SchedulePanelDetailLabels } from './schedule-panel-detail-types'
import { styles } from './parts/schedulePanelDetailStyles'

export function ScheduleTableHeader({
  text,
  t,
}: {
  text: (key: keyof SchedulePanelDetailLabels) => string
  t: ReturnType<typeof useT>
}) {
  return (
    <thead {...stylex.props(styles.rowGroup)}>
      <tr {...stylex.props(styles.row, styles.rowHeader)} aria-rowindex={1}>
        <th scope="col" {...stylex.props(styles.headerCell, styles.identity)}>
          {text('upstreamModel')} / {text('group')}
        </th>
        <th
          scope="col"
          {...stylex.props(styles.headerCell, styles.statusCell, styles.headerCentered)}
        >
          {text('status')}
        </th>
        <th scope="col" {...stylex.props(styles.headerCell, styles.metrics, styles.headerCentered)}>
          <span>{text('group24h')}</span> <span>{text('callsSuccessRate')}</span>
        </th>
        <th
          scope="col"
          {...stylex.props(styles.headerCell, styles.settingsHead, styles.headerCentered)}
        >
          <span>{text('priority')}</span>
          <span>{text('weight')}</span>
          <span>{text('reasoning')}</span>
        </th>
        <th
          scope="col"
          {...stylex.props(styles.headerCell, styles.cellShare, styles.headerCentered)}
        >
          {text('share')}
        </th>
        <th scope="col" {...stylex.props(styles.headerCell, styles.actions, styles.headerCentered)}>
          {t('monitor.schedule.detail.actions')}
        </th>
      </tr>
    </thead>
  )
}
