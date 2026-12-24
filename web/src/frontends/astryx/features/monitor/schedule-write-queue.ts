import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import {
  getModelRouteScheduleDetail,
  isModelRouteScheduleRevisionConflict,
  modelRouteScheduleDetailQueryOptions,
  updateModelRouteSchedule,
  type ModelRouteScheduleDetailDto,
  type ModelRouteSchedulePatchRequest,
} from '@shared/control/resources/model-route-schedule'
import type { MessageId } from '@shared/i18n/message-ids'

import { rowKey } from './schedule-detail-model'
import { contextKey, sameToggleTarget } from './schedule-write-target'

export type WriteBlock = { kind: 'unknown' | 'refresh'; revision?: number }

export interface WriteQueue {
  tail: Promise<boolean>
  revision: number
  initialRevision: number
  context: string
  count: number
  aborted: boolean
  externalChange: boolean
  ownEnabled: Map<string, boolean>
  revisions: Set<number>
  observed?: ModelRouteScheduleDetailDto
}

export function createWriteQueue(
  body: ModelRouteSchedulePatchRequest,
  context: string,
): WriteQueue {
  return {
    tail: Promise.resolve(true),
    revision: body.snapshot_revision,
    initialRevision: body.snapshot_revision,
    context,
    count: 0,
    aborted: false,
    externalChange: false,
    ownEnabled: new Map(),
    revisions: new Set([body.snapshot_revision]),
  }
}

export async function observeCommittedWrite({
  apiClient,
  queryClient,
  toast,
  mountedRef,
  currentDetailRef,
  dirtyRef,
  blockWrite,
  staleDraftRef,
  setSaveStatus,
  setSaveError,
  t,
  current,
  context,
  active,
  committedRevision,
  revision,
}: {
  apiClient: Parameters<typeof getModelRouteScheduleDetail>[0]
  queryClient: Parameters<typeof applyInvalidationPlan>[0]
  toast: { show: (options: { message: string; tone: 'danger' }) => void }
  mountedRef: { current: boolean }
  currentDetailRef: { current: ModelRouteScheduleDetailDto | undefined }
  dirtyRef: { current: boolean }
  blockWrite: (context: string, kind: WriteBlock['kind'], revision?: number) => void
  staleDraftRef: { current: boolean }
  setSaveStatus: (status: 'idle' | 'saved' | 'error') => void
  setSaveError: (error: string) => void
  t: (key: MessageId) => string
  current: ModelRouteScheduleDetailDto
  context: string
  active: WriteQueue
  committedRevision: number
  revision: number
}): Promise<boolean> {
  try {
    const refreshed = await getModelRouteScheduleDetail(apiClient, {
      protocol: current.protocol,
      external_model: current.external_model ?? '',
      operation: current.operation,
    })
    if (
      !mountedRef.current ||
      currentDetailRef.current === undefined ||
      contextKey(currentDetailRef.current) !== context
    )
      return false
    if (committedRevision !== revision + 1 || refreshed.snapshot_revision !== committedRevision) {
      active.externalChange = true
      if (dirtyRef.current) staleDraftRef.current = true
      if (active.count > 1 && contextKey(currentDetailRef.current) === context) {
        setSaveStatus('error')
        setSaveError(t('monitor.schedule.detail.conflict' as MessageId))
        toast.show({ message: t('monitor.schedule.detail.conflict' as MessageId), tone: 'danger' })
      }
      return false
    }
    queryClient.setQueryData(
      modelRouteScheduleDetailQueryOptions(apiClient, {
        protocol: current.protocol,
        external_model: current.external_model ?? '',
        operation: current.operation,
      }).queryKey,
      refreshed,
    )
    active.revision = refreshed.snapshot_revision
    active.revisions.add(refreshed.snapshot_revision)
    active.observed = refreshed
    await applyInvalidationPlan(queryClient, mutationInvalidationPlans.modelRouteSchedule.update)
    return true
  } catch {
    blockWrite(context, 'refresh', committedRevision)
    if (
      mountedRef.current &&
      currentDetailRef.current !== undefined &&
      contextKey(currentDetailRef.current) === context
    ) {
      toast.show({
        message: t('monitor.schedule.detail.refreshAfterWriteFailed' as MessageId),
        tone: 'danger',
      })
    }
    return false
  }
}

export async function sendCoordinatedWrite({
  apiClient,
  mountedRef,
  currentDetailRef,
  dirtyRef,
  blockWrite,
  staleDraftRef,
  body,
  current,
  context,
  active,
  toggle: _toggle,
}: {
  apiClient: Parameters<typeof getModelRouteScheduleDetail>[0]
  mountedRef: { current: boolean }
  currentDetailRef: { current: ModelRouteScheduleDetailDto | undefined }
  dirtyRef: { current: boolean }
  blockWrite: (context: string, kind: WriteBlock['kind'], revision?: number) => void
  staleDraftRef: { current: boolean }
  body: ModelRouteSchedulePatchRequest
  current: ModelRouteScheduleDetailDto
  context: string
  active: WriteQueue
  toggle?: { groupID: number; entryID: string; enabled: boolean }
}): Promise<{ revision: number; response: Awaited<ReturnType<typeof updateModelRouteSchedule>> }> {
  let revision = active.revision
  let response: Awaited<ReturnType<typeof updateModelRouteSchedule>>
  for (let retries = 0; ; retries++) {
    try {
      response = await updateModelRouteSchedule(apiClient, { ...body, snapshot_revision: revision })
      break
    } catch (failure) {
      if (!isModelRouteScheduleRevisionConflict(failure)) {
        blockWrite(context, 'unknown')
        throw failure
      }
      if (_toggle === undefined || retries >= 2) throw failure
      const refreshed = await getModelRouteScheduleDetail(apiClient, {
        protocol: current.protocol,
        external_model: current.external_model ?? '',
        operation: current.operation,
      })
      active.externalChange = true
      active.observed = refreshed
      if (dirtyRef.current) staleDraftRef.current = true
      if (
        !mountedRef.current ||
        currentDetailRef.current === undefined ||
        contextKey(currentDetailRef.current) !== context ||
        !sameToggleTarget(
          current,
          refreshed,
          _toggle.groupID,
          _toggle.entryID,
          active.ownEnabled.get(rowKey(_toggle.groupID, _toggle.entryID)),
        )
      )
        throw failure
      revision = refreshed.snapshot_revision
      active.revision = revision
      active.revisions.add(revision)
    }
  }
  return { revision, response }
}
