import { useEffect, useRef } from 'react'
import type { GroupSettingsDto } from '@shared/control/types'
import { useUnsavedChanges } from '../../../app/use-unsaved-changes'
import { makeAllowRouteUpdate } from './group-settings-editor-core'
export type GroupSettingsEditorSyncInput = {
  saved: GroupSettingsDto | undefined
  queryData: GroupSettingsDto | undefined
  dirty: boolean
  mutationPending: boolean
  deleted: boolean
  blocked: boolean
  unified: boolean
  resetSavedDraft: (settings: GroupSettingsDto) => void
  clearSavedFeedback: () => void
}
export function useGroupSettingsEditorSync({
  saved,
  queryData,
  dirty,
  mutationPending,
  deleted,
  blocked,
  unified,
  resetSavedDraft,
  clearSavedFeedback,
}: GroupSettingsEditorSyncInput) {
  const query = { data: queryData }
  // Latest-value refs read by effects and async continuations. Written in the
  // first passive effect of every commit (react-hooks/refs forbids render-time
  // writes); declared before the effects that consume them.
  const resetSavedDraftRef = useRef(resetSavedDraft)
  const stateRef = useRef({ dirty, mutationPending, deleted, blocked })
  const savedRef = useRef(saved)
  const consumeCurrentQueryRef = useRef<() => void>(() => {})
  function consumeCurrentQuery(): void {
    const latest = query.data
    if (
      !latest ||
      latest === savedRef.current ||
      stateRef.current.dirty ||
      stateRef.current.mutationPending ||
      stateRef.current.deleted
    ) {
      return
    }
    resetSavedDraftRef.current(latest)
  }
  const { dialog: unsavedChangesDialog } = useUnsavedChanges({
    dirty,
    blocked: mutationPending,
    allowRouteUpdate: makeAllowRouteUpdate(unified),
  })
  // Sync pass — must run before every effect that reads the refs above.
  useEffect(() => {
    resetSavedDraftRef.current = resetSavedDraft
    stateRef.current = { dirty, mutationPending, deleted, blocked }
    savedRef.current = saved
    consumeCurrentQueryRef.current = consumeCurrentQuery
  })
  // Classic watch(query.data, {immediate}): hydrate the draft whenever fresh
  // settings land and the surface is idle.
  useEffect(() => {
    const latest = query.data
    if (!latest) return
    const { dirty: isDirty, mutationPending: isPending, deleted: isDeleted } = stateRef.current
    if (latest === savedRef.current || isDirty || isPending || isDeleted) return
    resetSavedDraftRef.current(latest)
  }, [query.data])
  // Classic watch(dirty): a fresh edit clears the saved flash; leaving dirty
  // re-consumes any settings that arrived while editing.
  const wasDirtyRef = useRef(dirty)
  useEffect(() => {
    if (dirty) clearSavedFeedback()
    else if (wasDirtyRef.current) consumeCurrentQueryRef.current()
    wasDirtyRef.current = dirty
  }, [dirty, clearSavedFeedback])
  // Classic watch([mutationPending, deleted]): re-consume after a mutation
  // settles or the group is deleted.
  const pendingSnapshotRef = useRef({ mutationPending, deleted })
  useEffect(() => {
    const last = pendingSnapshotRef.current
    pendingSnapshotRef.current = { mutationPending, deleted }
    if (last.mutationPending === mutationPending && last.deleted === deleted) return
    consumeCurrentQueryRef.current()
  }, [mutationPending, deleted])
  return { unsavedChangesDialog, consumeCurrentQuery, stateRef }
}
