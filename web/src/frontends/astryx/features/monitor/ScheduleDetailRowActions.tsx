import type { JSX } from 'react'
import { Button, Divider, HStack, Icon, Popover, Switch, Text, Tooltip, VStack } from '@astryxdesign/core'
import { TableCell } from '@astryxdesign/core/Table'
import { Ellipsis } from 'lucide-react'
import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'
import { ScheduleNumberInput } from './ScheduleNumberInput'
import { FIELD_BOUNDS, fieldKey } from './schedule-detail-model'

export type ScheduleRowMenuProps = Pick<
  SchedulePanelDetailViewProps,
  | 't'
  | 'text'
  | 'draftMap'
  | 'invalidInputs'
  | 'pending'
  | 'menuRow'
  | 'setMenuRow'
  | 'inputValue'
  | 'setInput'
  | 'breakerRecoveryLabel'
  | 'requestProbe'
  | 'onOpenPrice'
> & {
  group: SchedulePanelDetailViewProps['rows'][number]['group']
  entry: SchedulePanelDetailViewProps['rows'][number]['entry']
  index: number
  rowKeyValue: string
  derived: boolean
  needsRecovery: boolean
  rowLabel: string
}

function ScheduleRowMenu({
  t,
  text,
  draftMap,
  invalidInputs,
  pending,
  menuRow,
  setMenuRow,
  inputValue,
  setInput,
  breakerRecoveryLabel,
  requestProbe,
  onOpenPrice,
  group,
  entry,
  index,
  rowKeyValue,
  derived,
  needsRecovery,
  rowLabel,
}: ScheduleRowMenuProps): JSX.Element {
  return (
    <Popover
      isOpen={menuRow === rowKeyValue}
      onOpenChange={(open) => setMenuRow(open ? rowKeyValue : null)}
      placement="below"
      alignment="end"
      width={300}
      label={t('monitor.schedule.detail.moreActions', {
        model: entry.model_id,
        group: group.group_name,
      })}
      closeButtonLabel={t('common.close')}
      content={
        <VStack gap={3} padding={2} onClick={(event) => event.stopPropagation()}>
          <HStack gap={2} wrap="wrap">
            <Button
              label={t('modelPrices.matrix.heading')}
              variant="secondary"
              size="sm"
              isDisabled={pending || onOpenPrice === undefined}
              onClick={() => {
                setMenuRow(null)
                onOpenPrice?.(group.group_id, entry.model_id)
              }}
            />
            {needsRecovery && (
              <Button
                label={t('monitor.modelProbe.button')}
                variant="secondary"
                size="sm"
                isDisabled={pending || derived}
                onClick={() => {
                  setMenuRow(null)
                  requestProbe(group.group_id, entry.model_id, !group.enabled)
                }}
              />
            )}
          </HStack>
          <Divider />
          <VStack gap={1.5}>
            <Text type="supporting" weight="medium">
              {t('monitor.schedule.detail.concurrencyLimit')}
            </Text>
            <ScheduleNumberInput
              id={`concurrency-${index}`}
              label={`${t('monitor.schedule.detail.concurrencyLimit')} ${rowLabel}`}
              value={inputValue(group.group_id, entry, 'concurrency_limit')}
              placeholder={String(entry.concurrency_limit ?? 0)}
              min={FIELD_BOUNDS.concurrency_limit.min}
              max={FIELD_BOUNDS.concurrency_limit.max}
              invalid={
                invalidInputs[fieldKey(group.group_id, entry.entry_id, 'concurrency_limit')] ===
                  true || draftMap[rowKeyValue]?.concurrency_limit === null
              }
              invalidMessage={t('monitor.schedule.detail.invalidConcurrencyLimit')}
              disabled={pending || derived}
              onChange={(value) => setInput(group.group_id, entry, 'concurrency_limit', value)}
            />
            <Text type="supporting" color="secondary">
              {t('monitor.schedule.detail.concurrencyHelp')}
            </Text>
          </VStack>
          <Divider />
          <VStack gap={0.5}>
            <Text type="supporting" weight="semibold">
              {text('breakerRecovery')}
            </Text>
            <Text type="supporting" color="secondary">
              {breakerRecoveryLabel(entry)}
            </Text>
          </VStack>
        </VStack>
      }
    >
      <Button
        label={`${t('monitor.schedule.detail.more')} ${rowLabel}`}
        icon={<Icon icon={Ellipsis} size="sm" />}
        isIconOnly
        variant="ghost"
        size="sm"
        isDisabled={pending}
      />
    </Popover>
  )
}

export function ScheduleActionsCell({
  menu,
  enabled,
  toggleLabel,
  toggleDisabled,
  recovering,
  toggleEntryEnabled,
  recover,
}: {
  menu: ScheduleRowMenuProps
  enabled: boolean
  toggleLabel: string
  toggleDisabled: boolean
} & Pick<
  SchedulePanelDetailViewProps,
  'recovering' | 'toggleEntryEnabled' | 'recover'
>): JSX.Element {
  const { t, text, group, entry, rowKeyValue, pending, derived, needsRecovery, requestProbe } = menu
  return (
    <TableCell onClick={(event) => event.stopPropagation()}>
      <HStack align="center" justify="end" gap={1.5} data-schedule-actions="">
        <Tooltip content={toggleLabel}>
          <HStack align="center">
            <Switch
              value={enabled}
              label={toggleLabel}
              isLabelHidden
              size="sm"
              isDisabled={toggleDisabled}
              onChange={(value) => {
                toggleEntryEnabled(group.group_id, entry, value)
              }}
              onKeyDown={(event) => {
                if (event.key !== 'Enter') return
                event.preventDefault()
                if (!event.repeat) {
                  toggleEntryEnabled(group.group_id, entry, !enabled)
                }
              }}
            />
          </HStack>
        </Tooltip>
        {needsRecovery ? (
          <Button
            label={text('recover')}
            isLoading={recovering === rowKeyValue}
            variant="secondary"
            size="sm"
            data-schedule-recover-btn=""
            isDisabled={pending || derived}
            onClick={() => {
              recover(group.group_id, entry)
            }}
          />
        ) : (
          <Button
            label={t('monitor.modelProbe.button')}
            variant="ghost"
            size="sm"
            data-schedule-probe-btn=""
            isDisabled={pending || derived}
            onClick={() => requestProbe(group.group_id, entry.model_id, !group.enabled)}
          />
        )}
        <ScheduleRowMenu {...menu} />
      </HStack>
    </TableCell>
  )
}
