import {
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type MutableRefObject,
  type SetStateAction,
} from 'react'

import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import {
  isModelRouteScheduleRevisionConflict,
  recoverModelRouteScheduleEntry,
  type ModelRouteScheduleDetailDto,
  type ModelRouteScheduleEntryDto,
  type ModelRouteSchedulePatchRequest,
} from '@shared/control/resources/model-route-schedule'
import type { ScheduleDrafts } from '@shared/routing/monitor-route'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import type { MessageId } from '@shared/i18n/message-ids'
import {
  buildPatchUpdates,
  cloneDrafts,
  rowKey,
  waitNextTick,
  withMapValue,
  withSetValue,
  withoutMapValue,
  withoutSetValue,
  type Draft,
} from './schedule-detail-model'
import { contextKey, sameToggleTarget } from './schedule-write-target'
import {
  createWriteQueue,
  observeCommittedWrite,
  sendCoordinatedWrite,
  type WriteBlock,
  type WriteQueue,
} from './schedule-write-queue'

async function runWithCleanup<T>(
  work: () => Promise<T>,
  cleanup: () => void | Promise<void>,
): Promise<T> {
  try {
    return await work()
  } finally {
    await cleanup()
  }
}

async function runWithErrorCleanup<T>(
  work: () => Promise<T>,
  onError: (error: unknown) => T | Promise<T>,
  cleanup?: () => void | Promise<void>,
): Promise<T> {
  try {
    return await work()
  } catch (error: unknown) {
    return await onError(error)
  } finally {
    if (cleanup !== undefined) await cleanup()
  }
}

export interface ScheduleWriteController {
  pending: boolean
  saveError: string
  recovering: string
  saveStatus: 'idle' | 'saved' | 'error'
  writeBlocks: ReadonlyMap<string, WriteBlock>
  optimisticEnabled: ReadonlyMap<string, boolean>
  preserveDraftRevisions: ReadonlySet<number>
  preserveDraftSnapshots: ReadonlyMap<number, ScheduleDrafts>
  staleDraftRef: MutableRefObject<boolean>
  setPreserveDraftRevisions: Dispatch<SetStateAction<ReadonlySet<number>>>
  setPreserveDraftSnapshots: Dispatch<SetStateAction<ReadonlyMap<number, ScheduleDrafts>>>
  setSaveStatus: Dispatch<SetStateAction<'idle' | 'saved' | 'error'>>
  setSaveError: Dispatch<SetStateAction<string>>
  coordinatedWrite: (
    body: ModelRouteSchedulePatchRequest,
    current: ModelRouteScheduleDetailDto,
    committed: (revision: number) => void,
    toggle?: { groupID: number; entryID: string; enabled: boolean },
  ) => Promise<boolean>
  toggleEntryEnabled: (
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    next: boolean,
    draftMap: Record<string, Draft>,
    text: (key: 'conflict') => string,
    onSaved: (revision: number, clearDrafts: boolean) => void,
    onRefresh: () => void,
  ) => Promise<void>
  save: (
    detail: ModelRouteScheduleDetailDto | undefined,
    draftMap: Record<string, Draft>,
    invalid: boolean,
    dirty: boolean,
    resetDrafts: () => void,
    emitDraftChange: (source: ScheduleDrafts) => void,
    onSaved: (revision: number, clearDrafts: boolean) => void,
    onRefresh: () => void,
    text: (key: 'conflict') => string,
  ) => Promise<boolean>
  recover: (
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    text: (key: 'recoverFailed') => string,
    onRecovered: (groupID: number, entryID: string) => void,
  ) => Promise<void>
}

export function useScheduleWriteController({
  detail,
  mountedRef,
  currentDetailRef,
  dirtyRef,
  t,
}: {
  detail: ModelRouteScheduleDetailDto | undefined
  mountedRef: MutableRefObject<boolean>
  currentDetailRef: MutableRefObject<ModelRouteScheduleDetailDto | undefined>
  dirtyRef: MutableRefObject<boolean>
  t: ReturnType<typeof useT>
}): ScheduleWriteController {
  const { apiClient, queryClient, toast } = useAppServices()

  const [pending, setPending] = useState(false)
  const [saveError, setSaveError] = useState('')
  const [recovering, setRecovering] = useState('')
  const [saveStatus, setSaveStatus] = useState<'idle' | 'saved' | 'error'>('idle')

  const [optimisticEnabled, setOptimisticEnabled] = useState<ReadonlyMap<string, boolean>>(
    new Map(),
  )
  const toggleCountsRef = useRef(new Map<string, number>())
  const writeBlocksRef = useRef(new Map<string, WriteBlock>())
  const [writeBlocks, setWriteBlocks] = useState(new Map<string, WriteBlock>())
  const staleDraftRef = useRef(false)
  const [preserveDraftRevisions, setPreserveDraftRevisions] = useState<ReadonlySet<number>>(
    new Set(),
  )
  const [preserveDraftSnapshots, setPreserveDraftSnapshots] = useState<
    ReadonlyMap<number, ScheduleDrafts>
  >(new Map())
  const writesRef = useRef<WriteQueue | null>(null)

  function blockWrite(context: string, kind: WriteBlock['kind'], revision?: number): void {
    const next = new Map(writeBlocksRef.current).set(context, { kind, revision })
    writeBlocksRef.current = next
    if (mountedRef.current) setWriteBlocks(next)
  }

  useEffect(() => {
    const context = detail === undefined ? '' : contextKey(detail)
    const target = writeBlocksRef.current.get(context)
    if (
      target?.kind === 'refresh' &&
      detail !== undefined &&
      target.revision !== undefined &&
      detail.snapshot_revision >= target.revision
    ) {
      const next = new Map(writeBlocksRef.current)
      next.delete(context)
      writeBlocksRef.current = next
      setWriteBlocks(next)
    }
  }, [detail, writeBlocks])

  async function coordinatedWrite(
    body: ModelRouteSchedulePatchRequest,
    current: ModelRouteScheduleDetailDto,
    committed: (revision: number) => void,
    toggle?: { groupID: number; entryID: string; enabled: boolean },
  ): Promise<boolean> {
    const context = contextKey(current)
    if (writesRef.current !== null && writesRef.current.context !== context) {
      writesRef.current.aborted = true
      writesRef.current = null
    }
    let queue = writesRef.current
    if (queue === null) {
      queue = createWriteQueue(body, context)
      writesRef.current = queue
    }
    const active = queue
    const previous = active.tail
    active.count++
    async function observe(committedRevision: number, revision: number): Promise<boolean> {
      return observeCommittedWrite({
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
      })
    }
    const task = (async () => {
      if (
        !(await previous) ||
        writeBlocksRef.current.has(context) ||
        (toggle === undefined && (active.externalChange || staleDraftRef.current)) ||
        active.aborted ||
        active.context !== context ||
        !active.revisions.has(body.snapshot_revision) ||
        !mountedRef.current ||
        currentDetailRef.current === undefined ||
        contextKey(currentDetailRef.current) !== context
      ) {
        throw new Error('schedule-write-conflict')
      }
      if (
        toggle !== undefined &&
        active.externalChange &&
        (active.observed === undefined ||
          !sameToggleTarget(
            current,
            active.observed,
            toggle.groupID,
            toggle.entryID,
            active.ownEnabled.get(rowKey(toggle.groupID, toggle.entryID)),
          ))
      )
        throw new Error('schedule-write-conflict')
      const { revision, response } = await sendCoordinatedWrite({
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
        toggle,
      })
      if (toggle !== undefined) {
        active.ownEnabled.set(rowKey(toggle.groupID, toggle.entryID), toggle.enabled)
      }
      committed(response.snapshot_revision_new)
      return observe(response.snapshot_revision_new, revision)
    })()
    active.tail = task.catch(() => false)
    return await runWithCleanup(
      () => task,
      () => {
        void previous.catch(() => false)
        active.count--
        if (active.count === 0 && writesRef.current === active) writesRef.current = null
      },
    )
  }

  async function toggleEntryEnabled(
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    next: boolean,
    draftMap: Record<string, Draft>,
    text: (key: 'conflict') => string,
    onSaved: (revision: number, clearDrafts: boolean) => void,
    onRefresh: () => void,
  ): Promise<void> {
    const current = detail
    const key = rowKey(groupID, entry.entry_id)
    if (
      current === undefined ||
      writeBlocksRef.current.has(contextKey(current)) ||
      entry.entry_id.startsWith('derived:')
    )
      return
    const revision = current.snapshot_revision
    toggleCountsRef.current.set(key, (toggleCountsRef.current.get(key) ?? 0) + 1)
    setOptimisticEnabled((previous) => withMapValue(previous, key, next))
    setPreserveDraftRevisions((previous) => withSetValue(previous, revision))
    setPreserveDraftSnapshots((previous) => withMapValue(previous, revision, cloneDrafts(draftMap)))
    await runWithErrorCleanup(
      () =>
        coordinatedWrite(
          {
            snapshot_revision: revision,
            protocol: current.protocol,
            external_model: current.external_model ?? '',
            operation: current.operation,
            updates: [{ group_id: groupID, entry_id: entry.entry_id, enabled: next }],
          },
          current,
          (nextRevision) => {
            if (
              mountedRef.current &&
              currentDetailRef.current !== undefined &&
              contextKey(currentDetailRef.current) === contextKey(current)
            ) {
              onSaved(nextRevision, false)
            }
          },
          { groupID, entryID: entry.entry_id, enabled: next },
        ),
      (toggleFailure: unknown) => {
        if (
          !mountedRef.current ||
          currentDetailRef.current === undefined ||
          contextKey(currentDetailRef.current) !== contextKey(current)
        )
          return undefined
        const conflict =
          isModelRouteScheduleRevisionConflict(toggleFailure) ||
          (toggleFailure instanceof Error && toggleFailure.message === 'schedule-write-conflict')
        setSaveStatus('error')
        setSaveError(
          conflict
            ? text('conflict')
            : t('monitor.schedule.detail.writeResultUnknown' as MessageId),
        )
        if (isModelRouteScheduleRevisionConflict(toggleFailure)) onRefresh()
        toast.show({
          message: conflict
            ? text('conflict')
            : t('monitor.schedule.detail.writeResultUnknown' as MessageId),
          tone: 'danger',
        })
        return undefined
      },
      async () => {
        await waitNextTick()
        setPreserveDraftRevisions((previous) => withoutSetValue(previous, revision))
        setPreserveDraftSnapshots((previous) => withoutMapValue(previous, revision))
        const remaining = (toggleCountsRef.current.get(key) ?? 1) - 1
        if (remaining === 0) {
          toggleCountsRef.current.delete(key)
          setOptimisticEnabled((previous) => withoutMapValue(previous, key))
        } else toggleCountsRef.current.set(key, remaining)
      },
    )
  }

  async function save(
    detail: ModelRouteScheduleDetailDto | undefined,
    draftMap: Record<string, Draft>,
    invalid: boolean,
    dirty: boolean,
    resetDrafts: () => void,
    emitDraftChange: (source: ScheduleDrafts) => void,
    onSaved: (revision: number, clearDrafts: boolean) => void,
    onRefresh: () => void,
    text: (key: 'conflict') => string,
  ): Promise<boolean> {
    if (detail === undefined || pending || invalid) return false
    if (!dirty) return true
    const block = writeBlocksRef.current.get(contextKey(detail))
    if (block !== undefined || staleDraftRef.current) {
      setSaveStatus('error')
      setSaveError(
        block?.kind === 'unknown'
          ? t('monitor.schedule.detail.writeResultUnknown' as MessageId)
          : block?.kind === 'refresh'
            ? t('monitor.schedule.detail.refreshAfterWriteFailed' as MessageId)
            : text('conflict'),
      )
      return false
    }
    const body: ModelRouteSchedulePatchRequest = {
      snapshot_revision: detail.snapshot_revision,
      protocol: detail.protocol,
      external_model: detail.external_model ?? '',
      operation: detail.operation,
      updates: buildPatchUpdates(detail, draftMap),
    }
    if (body.updates.length === 0) return false
    setPending(true)
    setSaveStatus('idle')
    setSaveError('')
    return await runWithErrorCleanup(
      async () => {
        let didCommit = false
        let resolveCommitted: ((value: boolean) => void) | undefined
        const committed = new Promise<boolean>((resolve) => {
          resolveCommitted = resolve
        })
        const writing = coordinatedWrite(body, detail, (revision) => {
          didCommit = true
          if (
            mountedRef.current &&
            currentDetailRef.current !== undefined &&
            contextKey(currentDetailRef.current) === contextKey(detail)
          ) {
            resetDrafts()
            emitDraftChange({})
            setSaveStatus('saved')
            onSaved(revision, true)
          }
          resolveCommitted?.(true)
        })
        return await Promise.race([committed, writing.then(() => didCommit)])
      },
      (saveFailure: unknown) => {
        if (
          !mountedRef.current ||
          currentDetailRef.current === undefined ||
          contextKey(currentDetailRef.current) !== contextKey(detail)
        )
          return false
        if (isModelRouteScheduleRevisionConflict(saveFailure)) onRefresh()
        setSaveStatus('error')
        setSaveError(
          isModelRouteScheduleRevisionConflict(saveFailure) ||
            (saveFailure instanceof Error && saveFailure.message === 'schedule-write-conflict')
            ? text('conflict')
            : t('monitor.schedule.detail.writeResultUnknown' as MessageId),
        )
        return false
      },
      () => {
        setPending(false)
      },
    )
  }

  async function recover(
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    text: (key: 'recoverFailed') => string,
    onRecovered: (groupID: number, entryID: string) => void,
  ): Promise<void> {
    const key = rowKey(groupID, entry.entry_id)
    setRecovering(key)
    setSaveError('')
    await runWithErrorCleanup(
      () =>
        recoverModelRouteScheduleEntry(apiClient, {
          group_id: groupID,
          entry_id: entry.entry_id,
          failure_version: entry.runtime.failure_version,
        }).then(async () => {
          await applyInvalidationPlan(
            queryClient,
            mutationInvalidationPlans.modelRouteSchedule.recover,
          )
          onRecovered(groupID, entry.entry_id)
        }),
      () => {
        setSaveError(text('recoverFailed'))
      },
      () => {
        setRecovering('')
      },
    )
  }

  return {
    pending,
    saveError,
    recovering,
    saveStatus,
    writeBlocks,
    optimisticEnabled,
    preserveDraftRevisions,
    preserveDraftSnapshots,
    staleDraftRef,
    setPreserveDraftRevisions,
    setPreserveDraftSnapshots,
    setSaveStatus,
    setSaveError,
    coordinatedWrite,
    toggleEntryEnabled,
    save,
    recover,
  }
}
