import * as stylex from '@stylexjs/stylex'
import { useT } from '../../app/i18n'
import type { SchedulePanelDetailLabels } from './schedule-panel-detail-types'
import { styles } from './parts/schedulePanelDetailStyles'

export function ScheduleTableHeader({ text, t }: { text: (key: keyof SchedulePanelDetailLabels) => string; t: ReturnType<typeof useT> }) {
  return (
                <div role="row" {...stylex.props(styles.row, styles.rowHeader)}>
                  <div role="columnheader" {...stylex.props(styles.headerCell, styles.identity)}>
                    {text('upstreamModel')} / {text('group')}
                  </div>
                  <div
                    role="columnheader"
                    {...stylex.props(styles.headerCell, styles.statusCell, styles.headerCentered)}
                  >
                    {text('status')}
                  </div>
                  <div
                    role="columnheader"
                    {...stylex.props(styles.headerCell, styles.metrics, styles.headerCentered)}
                  >
                    <span>{text('group24h')}</span> <span>{text('callsSuccessRate')}</span>
                  </div>
                  <div
                    role="columnheader"
                    {...stylex.props(styles.headerCell, styles.settingsHead, styles.headerCentered)}
                  >
                    <span>{text('priority')}</span>
                    <span>{text('weight')}</span>
                    <span>{text('reasoning')}</span>
                  </div>
                  <div
                    role="columnheader"
                    {...stylex.props(styles.headerCell, styles.cellShare, styles.headerCentered)}
                  >
                    {text('share')}
                  </div>
                  <div
                    role="columnheader"
                    {...stylex.props(styles.headerCell, styles.actions, styles.headerCentered)}
                  >
                    {t('monitor.schedule.detail.actions')}
                  </div>
                </div>
  )
}
