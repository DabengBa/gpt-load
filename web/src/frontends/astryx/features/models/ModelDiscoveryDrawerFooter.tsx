import { Button, Stack, Text } from '@astryxdesign/core'
import type { ReactNode } from 'react'

import type { ModelDiscoveryDrawerLabels } from '@shared/domain/models/model-draft'

export interface ModelDiscoveryDrawerFooterProps {
  labels: ModelDiscoveryDrawerLabels
  narrow: boolean
  blocked: boolean
  loading: boolean
  selectedCount: number
  selectableVisibleCount: number
  allVisibleSelected: boolean
  selectedDetail: string
  footerActions?: ReactNode
  onToggleVisible: () => void
  onCancel: () => void
  onConfirm: () => void
}

export function ModelDiscoveryDrawerFooter({
  labels,
  narrow,
  blocked,
  loading,
  selectedCount,
  selectableVisibleCount,
  allVisibleSelected,
  selectedDetail,
  footerActions,
  onToggleVisible,
  onCancel,
  onConfirm,
}: ModelDiscoveryDrawerFooterProps) {
  return (
    <Stack
      direction={narrow ? 'vertical' : 'horizontal'}
      align={narrow ? 'stretch' : 'center'}
      justify="between"
      gap={3}
      width="100%"
    >
      <Stack direction="horizontal" align="center" justify={narrow ? 'between' : 'start'} gap={2}>
        <Button
          variant="secondary"
          size="sm"
          isDisabled={blocked || loading || selectableVisibleCount === 0}
          onClick={onToggleVisible}
          label={allVisibleSelected ? labels.deselectAll : labels.selectAll}
        />
        <Text as="span" type="supporting" color="secondary" aria-live="polite">
          {labels.selected(selectedCount)}
        </Text>
        <Text as="span" type="supporting" color="secondary" aria-live="polite">
          {selectedDetail}
        </Text>
      </Stack>
      <Stack direction="horizontal" align="center" gap={2}>
        {footerActions}
        <Button
          variant="secondary"
          size="sm"
          isDisabled={blocked || loading}
          onClick={onCancel}
          label={labels.cancel}
        />
        <Button
          size="sm"
          isDisabled={blocked || loading || selectedCount === 0}
          onClick={onConfirm}
          label={labels.confirm}
        />
      </Stack>
    </Stack>
  )
}
