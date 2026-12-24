import { Button, Icon, Stack, StackItem, Text, Toolbar } from '@astryxdesign/core'
import { Save } from 'lucide-react'

import type { MessageId } from '@shared/i18n/message-ids'

import type { useT } from '../../../app/i18n'
import { DrawerOperations } from './drawerOperations'

export interface DrawerFooterProps {
  t: ReturnType<typeof useT>
  editing: boolean
  closeBlocked: boolean
  pending: boolean
  valid: boolean
  dirty: boolean
  createOperationActive: boolean
  editReconciliation: unknown
  saveBlockerKey: MessageId | ''
  blockerAnchor: 'name' | 'rpm' | 'costLimits' | 'scope' | null
  saveLabel: string
  formLocked: boolean
  rotateActionDisabled: boolean
  base: Parameters<typeof DrawerOperations>[0]['base'] | null
  total: number
  rotateOperation: Parameters<typeof DrawerOperations>[0]['rotateOperation']
  rotateOpen: boolean
  deleteOpen: boolean
  onRotateOpenChange: (open: boolean) => void
  onDeleteOpenChange: (open: boolean) => void
  onRotatePendingChange: (value: boolean) => void
  onRotateOperationChange: Parameters<typeof DrawerOperations>[0]['onRotateOperationChange']
  onRotated: Parameters<typeof DrawerOperations>[0]['onRotated']
  onDeleted: (name: string) => void
  onFocusBlocker: () => void
  onCancel: () => void
  onSave: () => void
}

export function DrawerFooter({
  t,
  editing,
  closeBlocked,
  pending,
  valid,
  dirty,
  createOperationActive,
  editReconciliation,
  saveBlockerKey,
  blockerAnchor,
  saveLabel,
  formLocked,
  rotateActionDisabled,
  base,
  total,
  rotateOperation,
  rotateOpen,
  deleteOpen,
  onRotateOpenChange,
  onDeleteOpenChange,
  onRotatePendingChange,
  onRotateOperationChange,
  onRotated,
  onDeleted,
  onFocusBlocker,
  onCancel,
  onSave,
}: DrawerFooterProps) {
  return (
    <Toolbar
      label={saveLabel}
      startContent={
        editing && base ? (
          <DrawerOperations
            t={t}
            base={base}
            total={total}
            formLocked={formLocked}
            rotateActionDisabled={rotateActionDisabled}
            rotateOperation={rotateOperation}
            rotateOpen={rotateOpen}
            deleteOpen={deleteOpen}
            onRotateOpenChange={onRotateOpenChange}
            onDeleteOpenChange={onDeleteOpenChange}
            onRotatePendingChange={onRotatePendingChange}
            onRotateOperationChange={onRotateOperationChange}
            onRotated={onRotated}
            onDeleted={onDeleted}
          />
        ) : undefined
      }
      centerContent={
        <StackItem size="fill">
          <Stack
            id="access-key-save-blocker"
            direction="horizontal"
            align="center"
            wrap="wrap"
            gap={1}
            role="status"
            aria-live="polite"
          >
            {saveBlockerKey ? (
              <>
                <Text as="span" type="supporting" color="secondary">
                  {t(saveBlockerKey)}
                </Text>
                {blockerAnchor && (
                  <Button
                    label={t('accessKeys.drawer.fixThisField')}
                    variant="ghost"
                    size="sm"
                    onClick={onFocusBlocker}
                  />
                )}
              </>
            ) : null}
          </Stack>
        </StackItem>
      }
      endContent={
        <Stack direction="horizontal" align="center" gap={2}>
          <Button
            variant="secondary"
            size="sm"
            label={t('common.cancel')}
            isDisabled={closeBlocked}
            onClick={onCancel}
          />
          <Button
            size="sm"
            icon={<Icon icon={Save} size="sm" />}
            label={saveLabel}
            aria-describedby="access-key-save-blocker"
            isLoading={pending}
            isDisabled={!editReconciliation && !createOperationActive && (!valid || !dirty)}
            onClick={onSave}
          />
        </Stack>
      }
    />
  )
}
