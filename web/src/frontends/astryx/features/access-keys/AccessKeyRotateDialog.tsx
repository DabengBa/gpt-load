import { Button, Dialog, DialogHeader, Layout, LayoutFooter } from '@astryxdesign/core'
import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef } from 'react'

import { useRotateDialogState } from './parts/rotateDialogState'

import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import { accessKeyResources, revealAccessKey } from '@shared/control/resources/access-keys'
import type { AccessKeyDto, AccessKeyRotateResultDto } from '@shared/control/types'
import { createUUID } from '@shared/lib/uuid'
import type { MessageId } from '@shared/i18n/message-ids'
import { findAccessKeyForReconciliation } from '@shared/domain/access-keys/access-key-edit-operation'
import type { PendingAccessKeyRotateOperation } from '@shared/domain/access-keys/access-key-rotate-operation'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { requestRotation } from './accessKeyDialogRequests'
import {
  applyRotationFailure,
  applyRotationSuccess,
  type RotateOperationDeps,
} from './accessKeyRotateOperation'

import { RotateDialogBody } from './parts/rotateDialogBody'

export function AccessKeyRotateDialog({
  keyRecord,
  open,
  onOpenChange,
  operation = null,
  onRotated,
  onPendingChange,
  onOperationChange,
}: {
  keyRecord: AccessKeyDto
  open: boolean
  onOpenChange: (open: boolean) => void
  operation?: PendingAccessKeyRotateOperation | null
  onRotated: (accessKey: AccessKeyDto) => void
  onPendingChange: (pending: boolean) => void
  onOperationChange: (operation: PendingAccessKeyRotateOperation | null) => void
}) {
  const t = useT()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const controllerRef = useRef<AbortController | null>(null)
  const {
    state: dialogState,
    setPending,
    resetOperation: resetState,
  } = useRotateDialogState(operation, onPendingChange)
  const { pending, failed, refreshFailed, operationState, operationID, result, current } =
    dialogState
  const { setFailed, setRefreshFailed, setOperationState, setOperationID, setResult, setCurrent } =
    dialogState

  useEffect(
    () => () => {
      controllerRef.current?.abort()
    },
    [],
  )

  const feedbackKey =
    operationState === 'reconciling'
      ? 'accessKeys.rotate.reconciling'
      : operationState === 'indeterminate'
        ? 'accessKeys.rotate.indeterminate'
        : ''
  const confirmLabel = result
    ? t('accessKeys.rotate.done')
    : operationState !== 'idle'
      ? t('accessKeys.rotate.checkResult')
      : t('accessKeys.rotate.confirm')
  const displayKey = result?.key ?? current?.masked_key ?? keyRecord.masked_key

  const resetOperation = () => {
    controllerRef.current?.abort()
    controllerRef.current = null
    resetState()
    onOperationChange(null)
  }

  const refreshQueries = async () => {
    try {
      await applyInvalidationPlan(queryClient, mutationInvalidationPlans.accessKey.rotate)
    } catch {
      void queryClient.invalidateQueries({ queryKey: accessKeyResources.collection.queryKey })
    }
  }

  const setDialogOpen = (value: boolean) => {
    if (!value && pending) return
    const refreshAfterClose = !value && result !== null
    if (refreshAfterClose) resetOperation()
    onOpenChange(value)
    if (refreshAfterClose) void refreshQueries()
  }

  const refreshCurrent = async (signal: AbortSignal): Promise<AccessKeyDto | null> => {
    try {
      return (await findAccessKeyForReconciliation(apiClient, keyRecord.id, signal)) ?? null
    } catch {
      setRefreshFailed(true)
      return null
    }
  }

  const resolveCurrentKey = async (): Promise<string> => {
    const value = await revealAccessKey(apiClient, keyRecord.id)
    return value.key
  }

  const confirmRotate = () => {
    if (pending) return Promise.resolve()
    if (result) {
      setDialogOpen(false)
      return Promise.resolve()
    }
    setPending(true)
    setFailed(false)
    setRefreshFailed(false)
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    const stale = () => controllerRef.current !== controller || !open
    const deps: RotateOperationDeps = {
      keyRecord,
      operationID,
      signal: controller.signal,
      isStale: stale,
      setResult,
      setCurrent,
      setOperationState,
      setFailed,
      onRotated,
      onOperationChange,
      refreshCurrent: () => refreshCurrent(controller.signal),
      resetRejected: () => {
        setOperationID(createUUID())
        setOperationState('idle')
      },
    }
    return requestRotation({
      apiClient,
      id: keyRecord.id,
      operationID: operationID,
      signal: controller.signal,
    })
      .then((rotation: AccessKeyRotateResultDto) => applyRotationSuccess(rotation, deps))
      .catch((error: unknown) => applyRotationFailure(error, deps))
      .finally(() => {
        if (controllerRef.current === controller) controllerRef.current = null
        setPending(false)
      })
  }

  return (
    <Dialog isOpen={open} onOpenChange={setDialogOpen} width={440}>
      <Layout
        header={
          <DialogHeader
            title={t('accessKeys.rotate.title')}
            subtitle={t('accessKeys.rotate.description', { name: keyRecord.name })}
            onOpenChange={setDialogOpen}
            hasDivider
          />
        }
        content={
          <RotateDialogBody
            t={t}
            open={open}
            feedbackKey={feedbackKey as MessageId | ''}
            failed={failed}
            refreshFailed={refreshFailed}
            hasResult={result !== null}
            displayKey={displayKey}
            hasRevealedKey={Boolean(result?.key)}
            keyID={keyRecord.id}
            updatedAtMS={result?.updated_at_ms ?? 0}
            onResolveKey={resolveCurrentKey}
          />
        }
        footer={
          <LayoutFooter hasDivider>
            <Button
              variant="secondary"
              label={result ? t('common.close') : t('common.cancel')}
              isDisabled={pending}
              onClick={() => setDialogOpen(false)}
            />
            <Button
              variant="destructive"
              label={confirmLabel}
              isLoading={pending}
              onClick={() => void confirmRotate()}
            />
          </LayoutFooter>
        }
      />
    </Dialog>
  )
}
