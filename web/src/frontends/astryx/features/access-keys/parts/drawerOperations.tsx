import { Button, Divider, Icon, Stack, Text } from '@astryxdesign/core'
import { RotateCcw, Trash2 } from 'lucide-react'
import type { ReactNode } from 'react'

import type { AccessKeyDto } from '@shared/control/types'
import type { PendingAccessKeyRotateOperation } from '@shared/domain/access-keys/access-key-rotate-operation'
import type { useT } from '../../../app/i18n'
import { AccessKeyDeleteDialog } from '../AccessKeyDeleteDialog'
import { AccessKeyRotateDialog } from '../AccessKeyRotateDialog'

interface DrawerOperationProps {
  t: ReturnType<typeof useT>
  base: AccessKeyDto
  total: number
  formLocked: boolean
  rotateActionDisabled: boolean
  rotateOperation: PendingAccessKeyRotateOperation | null
  rotateOpen: boolean
  deleteOpen: boolean
  onRotateOpenChange: (open: boolean) => void
  onDeleteOpenChange: (open: boolean) => void
  onRotatePendingChange: (pending: boolean) => void
  onRotateOperationChange: (operation: PendingAccessKeyRotateOperation | null) => void
  onRotated: (next: AccessKeyDto) => void
  onDeleted: (name: string) => void
}

export function DrawerOperations({
  t,
  base,
  total,
  formLocked,
  rotateActionDisabled,
  rotateOperation,
  rotateOpen,
  deleteOpen,
  onRotateOpenChange,
  onDeleteOpenChange,
  onRotatePendingChange,
  onRotateOperationChange,
  onRotated,
  onDeleted,
}: DrawerOperationProps): ReactNode {
  return (
    <Stack direction="horizontal" align="center" gap={2}>
      <Text as="span" type="supporting" color="secondary">
        {t('accessKeys.drawer.dangerZone')}
      </Text>
      <Button
        variant="secondary"
        size="sm"
        isDisabled={rotateActionDisabled}
        icon={<Icon icon={RotateCcw} size="sm" />}
        label={rotateOperation ? t('accessKeys.rotate.checkResult') : t('accessKeys.rotate.open')}
        onClick={() => onRotateOpenChange(true)}
      />
      <AccessKeyRotateDialog
        keyRecord={base}
        open={rotateOpen}
        onOpenChange={onRotateOpenChange}
        operation={rotateOperation}
        onPendingChange={onRotatePendingChange}
        onOperationChange={onRotateOperationChange}
        onRotated={onRotated}
      />
      <Button
        variant="destructive"
        size="sm"
        isDisabled={formLocked}
        icon={<Icon icon={Trash2} size="sm" />}
        label={t('accessKeys.delete.open')}
        onClick={() => onDeleteOpenChange(true)}
      />
      <AccessKeyDeleteDialog
        keyRecord={base}
        total={total}
        open={deleteOpen}
        onOpenChange={onDeleteOpenChange}
        onDeleted={onDeleted}
      />
      <Divider orientation="vertical" />
    </Stack>
  )
}
