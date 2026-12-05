import type { AccessKeyDto } from '@shared/control/types'
import type { CreateAccessKeyRequest } from '@shared/control/resources/access-keys'
import type { PendingAccessKeyEditOperation } from '@shared/domain/access-keys/access-key-edit-operation'
import {
  createAccessKeyDraft,
  type AccessKeyDraft,
} from '@shared/domain/access-keys/access-key-patch'
import {
  createAccessKeyDrawerCore,
  type AccessKeyDrawerDeps,
  type AccessKeyDrawerRuntime,
} from './access-key-drawer-core'
import { reconcileAccessKeyDrawerEdit, saveAccessKeyDrawer } from './access-key-drawer-workflows'

export {
  isAccessKeyDrawerCreateOperationActive,
  isAccessKeyDrawerUnsavedDirty,
} from './access-key-drawer-core'

export type AccessKeyDrawerMutationState = 'idle' | 'indeterminate' | 'reconciling'

export interface AccessKeyDrawerSnapshot {
  revision: number
  base: AccessKeyDto | null
  draft: AccessKeyDraft
  operationID: string
  createPayload: CreateAccessKeyRequest | null
  createOperationRetained: boolean
  editOperationRetained: boolean
  pending: boolean
  rotationPending: boolean
  failed: boolean
  mutationState: AccessKeyDrawerMutationState
  editReconciliation: PendingAccessKeyEditOperation | null
  editNotApplied: boolean
  modelInput: string
}

const idleRuntime: AccessKeyDrawerRuntime = {
  isOpen: () => false,
  onSaved: () => {},
  onDeleted: () => {},
  setCreateOperation: () => {},
  setEditOperation: () => {},
}

export function createAccessKeyDrawerController(deps: AccessKeyDrawerDeps) {
  let runtime: AccessKeyDrawerRuntime = idleRuntime
  const ops: AccessKeyDrawerDeps & AccessKeyDrawerRuntime = {
    client: deps.client,
    queryClient: deps.queryClient,
    generateOperationID: deps.generateOperationID,
    isOpen: () => runtime.isOpen(),
    onSaved: (kind, name) => runtime.onSaved(kind, name),
    onDeleted: (name) => runtime.onDeleted(name),
    setCreateOperation: (operation) => runtime.setCreateOperation(operation),
    setEditOperation: (operation) => runtime.setEditOperation(operation),
  }
  const core = createAccessKeyDrawerCore(ops)
  const { listeners } = core
  const patchState = core.patchState
  const clearLocalState = core.clearLocalState
  const resetForOpen = core.resetForOpen

  return {
    subscribe(listener: () => void): () => void {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
    getSnapshot(): AccessKeyDrawerSnapshot {
      return core.getSnapshot()
    },
    resetForOpen,
    close: clearLocalState,
    setDraft(draft: AccessKeyDraft): void {
      patchState({ draft })
    },
    setModelInput(value: string): void {
      patchState({ modelInput: value })
    },
    setRotationPending(value: boolean): void {
      patchState({ rotationPending: value })
    },
    applyRotated(accessKey: AccessKeyDto): void {
      patchState({ base: accessKey, draft: createAccessKeyDraft(accessKey) })
    },
    applyDeleted(name: string): void {
      clearLocalState()
      ops.setEditOperation(null)
      ops.onDeleted(name)
    },
    save: (valid: boolean) => saveAccessKeyDrawer(core, valid),
    reconcileEdit: () => reconcileAccessKeyDrawerEdit(core),
    setRuntime(next: AccessKeyDrawerRuntime): void {
      runtime = next
    },
    dispose(): void {
      core.getController()?.abort()
      core.setController(null)
      listeners.clear()
    },
  }
}
