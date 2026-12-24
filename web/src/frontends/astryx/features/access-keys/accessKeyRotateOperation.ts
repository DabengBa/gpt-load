import { classifyMutationOutcome } from '@shared/control/mutation-outcome'
import type { AccessKeyDto, AccessKeyRotateResultDto } from '@shared/control/types'
import { RequestCancelledError } from '@shared/http/errors'
import type { PendingAccessKeyRotateOperation } from '@shared/domain/access-keys/access-key-rotate-operation'

type RotateState = 'idle' | 'indeterminate' | 'reconciling'

export interface RotateOperationDeps {
  keyRecord: AccessKeyDto
  operationID: string
  signal: AbortSignal
  isStale: () => boolean
  setResult: (result: AccessKeyRotateResultDto | null) => void
  setCurrent: (current: AccessKeyDto | null) => void
  setOperationState: (state: RotateState) => void
  setFailed: (failed: boolean) => void
  onRotated: (key: AccessKeyDto) => void
  onOperationChange: (operation: PendingAccessKeyRotateOperation | null) => void
  refreshCurrent: () => Promise<AccessKeyDto | null>
  resetRejected: () => void
}

export async function applyRotationSuccess(
  rotation: AccessKeyRotateResultDto,
  deps: RotateOperationDeps,
): Promise<void> {
  if (deps.isStale()) return
  deps.setResult(rotation)
  let resolved: AccessKeyDto = rotation
  if (rotation.replayed) resolved = (await deps.refreshCurrent()) ?? rotation
  deps.setCurrent(resolved)
  deps.onRotated(resolved)
  deps.onOperationChange(null)
  deps.setOperationState('idle')
}

export async function applyRotationFailure(
  error: unknown,
  deps: RotateOperationDeps,
): Promise<void> {
  if (deps.isStale() || error instanceof RequestCancelledError) return
  const outcome = classifyMutationOutcome({ kind: 'error', error, requestSent: true })
  if (outcome.kind === 'indeterminate' || outcome.kind === 'reconciling') {
    deps.setOperationState(outcome.kind)
    deps.onOperationChange({
      base: deps.keyRecord,
      idempotencyKey: deps.operationID,
      state: outcome.kind,
    })
    return
  }
  if (outcome.kind === 'failed' && outcome.reason === 'expired-known') {
    const latest = await deps.refreshCurrent()
    if (latest) {
      deps.setCurrent(latest)
      deps.setResult({ ...latest, replayed: true })
      deps.onRotated(latest)
      deps.onOperationChange(null)
      deps.setOperationState('idle')
    } else {
      deps.setOperationState('indeterminate')
      deps.onOperationChange({
        base: deps.keyRecord,
        idempotencyKey: deps.operationID,
        state: 'indeterminate',
      })
    }
    return
  }
  if (outcome.kind === 'failed' && outcome.reason === 'retryable-precondition') {
    deps.setOperationState('reconciling')
    deps.onOperationChange({
      base: deps.keyRecord,
      idempotencyKey: deps.operationID,
      state: 'reconciling',
    })
    return
  }
  deps.setFailed(true)
  if (outcome.kind === 'failed' && outcome.reason === 'rejected') {
    deps.resetRejected()
    deps.onOperationChange(null)
  }
}
