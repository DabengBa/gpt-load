import { Text } from '@astryxdesign/core'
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
          <Text as="span" type="inherit">{text('group24h')}</Text> <Text as="span" type="inherit">{text('callsSuccessRate')}</Text>
        </TableHeaderCell>
        <TableHeaderCell
          scope="col"
          xstyle={[styles.headerCell, styles.settingsHead, styles.headerCentered]}
        >
          <Text as="span" type="inherit">{text('priority')}</Text>
          <Text as="span" type="inherit">{text('weight')}</Text>
          <Text as="span" type="inherit">{text('reasoning')}</Text>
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
