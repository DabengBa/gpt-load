import type { QueryClient } from '@tanstack/react-query'
import type { ApiClient } from '@shared/http/client'
import type { AccessKeyDto } from '@shared/control/types'
import {
  createAccessKeyDraft,
  createAccessKeyDraftFromCreateInput,
  createAccessKeyDraftFromUpdate,
  isAccessKeyDraftDirty,
  type AccessKeyDraft,
} from '@shared/domain/access-keys/access-key-patch'
import {
  cloneAccessKeyCreatePayload,
  type PendingAccessKeyCreateOperation,
} from '@shared/domain/access-keys/access-key-create-operation'
import type { PendingAccessKeyEditOperation } from '@shared/domain/access-keys/access-key-edit-operation'
import type { AccessKeyDrawerSnapshot } from './access-key-drawer'

export interface AccessKeyDrawerOpenInput {
  accessKey: AccessKeyDto | null
  createOperation: PendingAccessKeyCreateOperation | null
  editOperation: PendingAccessKeyEditOperation | null
}

export interface AccessKeyDrawerDeps {
  client: ApiClient
  queryClient: QueryClient
  generateOperationID(): string
}

export interface AccessKeyDrawerRuntime {
  isOpen(): boolean
  onSaved(kind: 'created' | 'updated', name: string): void
  onDeleted(name: string): void
  setCreateOperation(operation: PendingAccessKeyCreateOperation | null): void
  setEditOperation(operation: PendingAccessKeyEditOperation | null): void
}

export type AccessKeyDrawerOps = AccessKeyDrawerDeps & AccessKeyDrawerRuntime

export interface AccessKeyDrawerCore {
  getState(): AccessKeyDrawerSnapshot
  getSnapshot(): AccessKeyDrawerSnapshot
  patchState(patch: Partial<AccessKeyDrawerSnapshot>): void
  clearLocalState(): void
  resetForOpen(input: AccessKeyDrawerOpenInput): void
  getController(): AbortController | null
  setController(controller: AbortController | null): void
  ops: AccessKeyDrawerOps
  listeners: Set<() => void>
}

export function isAccessKeyDrawerCreateOperationActive(snapshot: AccessKeyDrawerSnapshot): boolean {
  return (
    snapshot.base === null &&
    snapshot.createPayload !== null &&
    (snapshot.mutationState !== 'idle' || snapshot.failed)
  )
}

export function isAccessKeyDrawerUnsavedDirty(snapshot: AccessKeyDrawerSnapshot): boolean {
  return (
    isAccessKeyDraftDirty(snapshot.draft, snapshot.base) &&
    !(isAccessKeyDrawerCreateOperationActive(snapshot) && snapshot.createOperationRetained) &&
    !(snapshot.editReconciliation !== null && snapshot.editOperationRetained)
  )
}

function createSnapshot(): AccessKeyDrawerSnapshot {
  return {
    revision: 0,
    base: null,
    draft: createAccessKeyDraft(),
    operationID: '',
    createPayload: null,
    createOperationRetained: false,
    editOperationRetained: false,
    pending: false,
    rotationPending: false,
    failed: false,
    mutationState: 'idle',
    editReconciliation: null,
    editNotApplied: false,
    modelInput: '',
  }
}

export function createAccessKeyDrawerCore(ops: AccessKeyDrawerOps): AccessKeyDrawerCore {
  let state = createSnapshot()
  let snapshot: AccessKeyDrawerSnapshot = { ...state }
  let controller: AbortController | null = null
  const listeners = new Set<() => void>()

  function notify(): void {
    snapshot = { ...state, revision: state.revision + 1 }
    state = snapshot
    for (const listener of listeners) listener()
  }

  function patchState(patch: Partial<AccessKeyDrawerSnapshot>): void {
    state = { ...state, ...patch }
    notify()
  }

  function clearLocalState(): void {
    controller?.abort()
    controller = null
    state = { ...createSnapshot(), revision: state.revision }
    notify()
  }

  function resetForOpen(input: AccessKeyDrawerOpenInput): void {
    const carriedCreateOperation = input.accessKey ? null : input.createOperation
    const carriedEditOperation =
      input.accessKey && input.editOperation?.base.id === input.accessKey.id
        ? input.editOperation
        : null
    state = {
      ...createSnapshot(),
      revision: state.revision,
      base: carriedEditOperation?.base ?? input.accessKey,
      draft: carriedCreateOperation
        ? createAccessKeyDraftFromCreateInput(carriedCreateOperation.payload)
        : carriedEditOperation
          ? createAccessKeyDraftFromUpdate(carriedEditOperation.base, carriedEditOperation.patch)
          : createAccessKeyDraft(input.accessKey),
      operationID: input.accessKey
        ? ''
        : (carriedCreateOperation?.idempotencyKey ?? ops.generateOperationID()),
      createPayload: carriedCreateOperation
        ? cloneAccessKeyCreatePayload(carriedCreateOperation.payload)
        : null,
      createOperationRetained: carriedCreateOperation !== null,
      editOperationRetained: carriedEditOperation !== null,
      mutationState: carriedCreateOperation?.state ?? carriedEditOperation?.state ?? 'idle',
      editReconciliation: carriedEditOperation,
      modelInput: '',
    }
    notify()
  }

  return {
    ops,
    listeners,
    getState: () => state,
    getSnapshot: () => snapshot,
    patchState,
    clearLocalState,
    resetForOpen,
    getController: () => controller,
    setController(next: AbortController | null): void {
      controller = next
    },
  }
}

export type { AccessKeyDraft }
