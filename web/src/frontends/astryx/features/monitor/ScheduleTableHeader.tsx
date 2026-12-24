import { TableHeader, TableHeaderCell, TableRow } from '@astryxdesign/core/Table'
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
    <TableHeader xstyle={styles.rowGroup}>
      <TableRow isHeaderRow xstyle={[styles.row, styles.rowHeader]} aria-rowindex={1}>
        <TableHeaderCell scope="col" xstyle={[styles.headerCell, styles.identity]}>
          {text('upstreamModel')} / {text('group')}
        </TableHeaderCell>
        <TableHeaderCell
          scope="col"
          xstyle={[styles.headerCell, styles.statusCell, styles.headerCentered]}
        >
          {text('status')}
        </TableHeaderCell>
        <TableHeaderCell
          scope="col"
          xstyle={[styles.headerCell, styles.metrics, styles.headerCentered]}
        >
          <span>{text('group24h')}</span> <span>{text('callsSuccessRate')}</span>
        </TableHeaderCell>
        <TableHeaderCell
          scope="col"
          xstyle={[styles.headerCell, styles.settingsHead, styles.headerCentered]}
        >
          <span>{text('priority')}</span>
          <span>{text('weight')}</span>
          <span>{text('reasoning')}</span>
        </TableHeaderCell>
        <TableHeaderCell
          scope="col"
          xstyle={[styles.headerCell, styles.cellShare, styles.headerCentered]}
        >
          {text('share')}
        </TableHeaderCell>
        <TableHeaderCell
          scope="col"
          xstyle={[styles.headerCell, styles.actions, styles.headerCentered]}
        >
          {t('monitor.schedule.detail.actions')}
        </TableHeaderCell>
      </TableRow>
    </TableHeader>
  )
}
