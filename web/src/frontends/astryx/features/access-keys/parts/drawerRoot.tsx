import type { RefObject } from 'react'

import type { AccessKeyDto, AccessKeyFiltersDto } from '@shared/control/types'
import type { GroupCatalogState } from '@shared/domain/access-keys/access-key-scope'
import type { PendingAccessKeyRotateOperation } from '@shared/domain/access-keys/access-key-rotate-operation'
import type { MessageId } from '@shared/i18n/message-ids'

import type { useT } from '../../../app/i18n'
import { DetailPanel } from '../../../components/DetailPanel'
import type { AccessKeyFormFieldsHandle } from '../AccessKeyFormFields'
import type { useAccessKeyDrawerController } from '../use-access-key-drawer'
import type { drawerDerived } from './drawerDerived'
import { DrawerContent } from './drawerContent'
import { DrawerFooter } from './drawerFooter'

type Snapshot = ReturnType<typeof useAccessKeyDrawerController>['snapshot']
type Derived = ReturnType<typeof drawerDerived>

export interface AccessKeyDrawerRootProps {
  t: ReturnType<typeof useT>
  open: boolean
  total: number
  groupCatalogState: GroupCatalogState
  valid: boolean
  rotateOperation: PendingAccessKeyRotateOperation | null
  snapshot: Snapshot
  derived: Derived
  controller: ReturnType<typeof useAccessKeyDrawerController>['controller']
  formFieldsRef: RefObject<AccessKeyFormFieldsHandle | null>
  protocolOptions: ReturnType<
    typeof import('@shared/domain/access-keys/access-key-options').accessKeyProtocolOptions
  >
  scopeState: {
    groupOptions: Parameters<typeof DrawerContent>[0]['groupOptions']
    modelOptions: Parameters<typeof DrawerContent>[0]['modelOptions']
    modelMismatch: boolean
    saveBlockerKey: MessageId | ''
  }
  scopeCallbacks: Omit<
    Parameters<typeof DrawerContent>[0],
    | 't'
    | 'snapshot'
    | 'base'
    | 'derived'
    | 'mutationFeedbackKey'
    | 'protocolOptions'
    | 'groupOptions'
    | 'modelOptions'
    | 'modelMismatch'
    | 'groupCatalogState'
    | 'modelInput'
    | 'formFieldsRef'
    | 'onNameChange'
    | 'onStatusChange'
    | 'onRpmLimitChange'
    | 'onConcurrencyLimitChange'
    | 'onCostLimitChange'
    | 'onExpirationModeChange'
    | 'onExpiresAtChange'
    | 'onSourceModeChange'
    | 'onAllowedCidrsChange'
    | 'onSubmit'
  >
  saveBlockerKey: MessageId | ''
  mutationFeedbackKey: MessageId | ''
  blockerAnchor: 'name' | 'rpm' | 'costLimits' | 'scope' | null
  saveLabel: string
  rotateActionDisabled: boolean
  rotateOpen: boolean
  deleteOpen: boolean
  onRotateOpenChange: (open: boolean) => void
  onDeleteOpenChange: (open: boolean) => void
  onRotateOperationChange: (operation: PendingAccessKeyRotateOperation | null) => void
  onRotated: (next: AccessKeyDto) => void
  onDeleted: (name: string) => void
  onFocusBlocker: () => void
  onSetOpen: (open: boolean) => void
  onSave: () => void
  onNameTouched: () => void
}

export function AccessKeyDrawerRoot({
  t,
  open,
  total,
  groupCatalogState,
  rotateOperation,
  snapshot,
  derived,
  controller,
  formFieldsRef,
  protocolOptions,
  scopeState,
  scopeCallbacks,
  saveBlockerKey,
  mutationFeedbackKey,
  blockerAnchor,
  saveLabel,
  rotateActionDisabled,
  rotateOpen,
  deleteOpen,
  onRotateOpenChange,
  onDeleteOpenChange,
  onRotateOperationChange,
  onRotated,
  onDeleted,
  onFocusBlocker,
  onSetOpen,
  onSave,
  onNameTouched,
  valid,
}: AccessKeyDrawerRootProps) {
  const { draft, base } = snapshot
  const { createOperationActive, closeBlocked, dirty } = derived
  const patchDraft = (patch: Partial<typeof draft>) => controller.setDraft({ ...draft, ...patch })
  const patchFilters = (patch: Partial<AccessKeyFiltersDto>) =>
    controller.setDraft({ ...draft, filters: { ...draft.filters, ...patch } })

  return (
    <DetailPanel
      isOpen={open}
      onOpenChange={(value) => onSetOpen(value)}
      title={t(derived.editing ? 'accessKeys.drawer.editTitle' : 'accessKeys.drawer.createTitle')}
      width="wide"
      subtitle={t(
        derived.editing
          ? 'accessKeys.drawer.editDescription'
          : 'accessKeys.drawer.createDescription',
      )}
      dismissible={!closeBlocked}
      footer={
        <DrawerFooter
          t={t}
          editing={derived.editing}
          closeBlocked={closeBlocked}
          pending={snapshot.pending}
          valid={valid}
          dirty={dirty}
          createOperationActive={createOperationActive}
          editReconciliation={snapshot.editReconciliation}
          saveBlockerKey={saveBlockerKey}
          blockerAnchor={blockerAnchor}
          saveLabel={saveLabel}
          formLocked={derived.formLocked}
          rotateActionDisabled={rotateActionDisabled}
          base={base}
          total={total}
          rotateOperation={rotateOperation}
          rotateOpen={rotateOpen}
          deleteOpen={deleteOpen}
          onRotateOpenChange={onRotateOpenChange}
          onDeleteOpenChange={onDeleteOpenChange}
          onRotatePendingChange={(value) => controller.setRotationPending(value)}
          onRotateOperationChange={onRotateOperationChange}
          onRotated={onRotated}
          onDeleted={onDeleted}
          onFocusBlocker={onFocusBlocker}
          onCancel={() => onSetOpen(false)}
          onSave={onSave}
        />
      }
    >
      <DrawerContent
        t={t}
        snapshot={snapshot}
        base={base}
        derived={derived}
        mutationFeedbackKey={mutationFeedbackKey}
        protocolOptions={protocolOptions}
        groupOptions={scopeState.groupOptions}
        modelOptions={scopeState.modelOptions}
        modelMismatch={scopeState.modelMismatch}
        groupCatalogState={groupCatalogState}
        modelInput={snapshot.modelInput}
        {...scopeCallbacks}
        formFieldsRef={formFieldsRef}
        onNameChange={(value) => {
          onNameTouched()
          patchDraft({ name: value })
        }}
        onStatusChange={(value) => patchDraft({ status: value })}
        onRpmLimitChange={(value) => patchDraft({ rpm_limit: value })}
        onConcurrencyLimitChange={(value) => patchDraft({ concurrency_limit: value })}
        onCostLimitChange={(value) => patchDraft({ costLimitRules: value })}
        onExpirationModeChange={(value) =>
          patchDraft({
            expirationMode: value,
            expires_at_ms: value === 'never' ? null : draft.expires_at_ms,
          })
        }
        onExpiresAtChange={(value) => patchDraft({ expires_at_ms: value })}
        onSourceModeChange={(value) => patchDraft({ sourceMode: value })}
        onAllowedCidrsChange={(value) => patchFilters({ allowed_cidrs: value })}
        onSubmit={onSave}
      />
    </DetailPanel>
  )
}
