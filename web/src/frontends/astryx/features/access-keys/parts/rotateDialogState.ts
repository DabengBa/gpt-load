import { useState } from 'react'

import type { AccessKeyDto, AccessKeyRotateResultDto } from '@shared/control/types'
import type { PendingAccessKeyRotateOperation } from '@shared/domain/access-keys/access-key-rotate-operation'
import { createUUID } from '@shared/lib/uuid'

type RotateOperationState = 'idle' | 'indeterminate' | 'reconciling'

type RotateDialogState = {
  pending: boolean
  failed: boolean
  refreshFailed: boolean
  operationState: RotateOperationState
  operationID: string
  result: AccessKeyRotateResultDto | null
  current: AccessKeyDto | null
  setFailed: (value: boolean) => void
  setRefreshFailed: (value: boolean) => void
  setOperationState: (value: RotateOperationState) => void
  setOperationID: (value: string) => void
  setResult: (value: AccessKeyRotateResultDto | null) => void
  setCurrent: (value: AccessKeyDto | null) => void
}

export function useRotateDialogState(
  operation: PendingAccessKeyRotateOperation | null | undefined,
  onPendingChange?: (value: boolean) => void,
) {
  const [pending, setPendingState] = useState(false)
  const [failed, setFailed] = useState(false)
  const [refreshFailed, setRefreshFailed] = useState(false)
  const [operationState, setOperationState] = useState<RotateOperationState>(
    operation?.state ?? 'idle',
  )
  const [operationID, setOperationID] = useState(operation?.idempotencyKey ?? createUUID())
  const [result, setResult] = useState<AccessKeyRotateResultDto | null>(null)
  const [current, setCurrent] = useState<AccessKeyDto | null>(null)
  const state: RotateDialogState = {
    pending,
    failed,
    refreshFailed,
    operationState,
    operationID,
    result,
    current,
    setFailed,
    setRefreshFailed,
    setOperationState,
    setOperationID,
    setResult,
    setCurrent,
  }
  const setPending = (value: boolean) => {
    setPendingState(value)
    onPendingChange?.(value)
  }
  function resetOperation() {
    setPending(false)
    setFailed(false)
    setRefreshFailed(false)
    setOperationState('idle')
    setOperationID(createUUID())
    setResult(null)
    setCurrent(null)
  }
  return { state, setPending, resetOperation }
}
