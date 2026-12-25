import { HStack, Text, VStack } from '@astryxdesign/core'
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
        <TableHeaderCell scope="col">
          {text('upstreamModel')} / {text('group')}
        </TableHeaderCell>
        <TableHeaderCell scope="col">{text('status')}</TableHeaderCell>
        <TableHeaderCell scope="col">
          <VStack gap={0.5} align="start">
            <Text as="span" type="inherit">
              {text('group24h')}
            </Text>
            <Text as="span" type="inherit">
              {text('callsSuccessRate')}
            </Text>
          </VStack>
        </TableHeaderCell>
        <TableHeaderCell scope="col">
          <HStack gap={2} align="center">
            <Text as="span" type="inherit">
              {text('priority')}
            </Text>
            <Text as="span" type="inherit">
              {text('weight')}
            </Text>
            <Text as="span" type="inherit">
              {text('reasoning')}
            </Text>
          </HStack>
        </TableHeaderCell>
        <TableHeaderCell scope="col">{text('share')}</TableHeaderCell>
        <TableHeaderCell scope="col">{t('monitor.schedule.detail.actions')}</TableHeaderCell>
      </TableRow>
    </TableHeader>
  )
}
