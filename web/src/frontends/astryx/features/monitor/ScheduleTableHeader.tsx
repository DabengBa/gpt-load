import { TableHeader, TableHeaderCell, TableRow } from '@astryxdesign/core/Table'
import { useT } from '../../app/i18n'
import type { SchedulePanelDetailLabels } from './schedule-panel-detail-types'

export function ScheduleTableHeader({
  text,
  t,
}: {
  text: (key: keyof SchedulePanelDetailLabels) => string
  t: ReturnType<typeof useT>
}) {
  return (
    <TableHeader>
      <TableRow isHeaderRow aria-rowindex={1}>
        <TableHeaderCell scope="col">{t('monitor.schedule.detail.modelGroupHeader')}</TableHeaderCell>
        <TableHeaderCell scope="col">{text('status')}</TableHeaderCell>
        <TableHeaderCell scope="col">{t('monitor.schedule.detail.metrics24hHeader')}</TableHeaderCell>
        <TableHeaderCell scope="col">{text('priority')}</TableHeaderCell>
        <TableHeaderCell scope="col">{text('weight')}</TableHeaderCell>
        <TableHeaderCell scope="col">{text('reasoning')}</TableHeaderCell>
        <TableHeaderCell scope="col">{t('monitor.schedule.detail.shareShort')}</TableHeaderCell>
        <TableHeaderCell scope="col">{t('monitor.schedule.detail.actions')}</TableHeaderCell>
      </TableRow>
    </TableHeader>
  )
}
