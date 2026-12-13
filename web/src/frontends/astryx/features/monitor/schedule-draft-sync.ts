import type { ScheduleDrafts } from '@shared/routing/monitor-route'

import {
  buildHydration,
  fieldKey,
  hasOwn,
  draftKey,
  withoutMapValue,
  withoutSetValue,
  type DetailKey,
  type Draft,
} from './schedule-detail-model'

interface ScheduleDraftSyncInput extends ScheduleDraftSyncResult {
  detailKey: DetailKey
  drafts: ScheduleDrafts
  draftsFingerprint: string
  rows: Parameters<typeof buildHydration>[0]
}

interface ScheduleDraftSyncResult {
  synced: { key: DetailKey; drafts: string }
  draftMap: Record<string, Draft>
  rawInputs: Record<string, string>
  invalidInputs: Record<string, boolean>
  pendingLocalDraftFingerprint: string | undefined
  preserveDraftRevisions: ReadonlySet<number>
  preserveDraftSnapshots: ReadonlyMap<number, ScheduleDrafts>
  saveStatus: 'idle' | 'saved' | 'error'
  saveError: string
}

export function scheduleDraftSync(
  input: ScheduleDraftSyncInput,
): ScheduleDraftSyncResult | undefined {
  const {
    detailKey,
    drafts,
    draftsFingerprint,
    rows,
    draftMap,
    rawInputs,
    invalidInputs,
    pendingLocalDraftFingerprint,
    preserveDraftRevisions,
    preserveDraftSnapshots,
    saveStatus,
  } = input
  let nextRevisions = preserveDraftRevisions
  let nextSnapshots = preserveDraftSnapshots
  let nextFingerprint = pendingLocalDraftFingerprint
  let hydrationSource: ScheduleDrafts | null = null
  const previousKey = input.synced.key
  const keyChanged =
    previousKey[0] !== detailKey[0] ||
    previousKey[1] !== detailKey[1] ||
    previousKey[2] !== detailKey[2]
  const draftsChanged = input.synced.drafts !== draftsFingerprint
  if (!keyChanged && !draftsChanged) return undefined
  // A newer observation must preserve edits. Apply the URL echo after the revision update.
  if (keyChanged) {
    const previousRevision = previousKey[0]
    const sameContext = previousKey[1] === detailKey[1] && previousKey[2] === detailKey[2]
    if (sameContext && previousRevision !== 0 && previousRevision !== detailKey[0]) {
      if (nextRevisions.has(previousRevision)) {
        nextRevisions = withoutSetValue(nextRevisions, previousRevision)
        const snapshot = nextSnapshots.get(previousRevision) ?? drafts
        nextSnapshots = withoutMapValue(nextSnapshots, previousRevision)
        hydrationSource = snapshot
      } else hydrationSource = draftMap
    } else hydrationSource = drafts
    nextFingerprint = undefined
  }
  if (draftsChanged) {
    if (nextFingerprint !== draftsFingerprint) hydrationSource = drafts
    nextFingerprint = undefined
  }
  let nextDraftMap = draftMap
  let nextRawInputs = rawInputs
  let nextInvalidInputs = invalidInputs
  let nextSaveStatus = saveStatus
  let nextSaveError = input.saveError
  if (hydrationSource !== null) {
    const hydrated = buildHydration(rows, hydrationSource)
    nextDraftMap = hydrated.draftMap
    const sameContext = previousKey[1] === detailKey[1] && previousKey[2] === detailKey[2]
    if (keyChanged && sameContext) {
      const existingFields = new Set<string>()
      const editedFields = new Set<string>()
      for (const { group, entry } of rows) {
        for (const field of ['weight', 'priority', 'concurrency_limit'] as const) {
          const key = fieldKey(group.group_id, entry.entry_id, field)
          existingFields.add(key)
          if (
            hasOwn(hydrated.draftMap[draftKey(group.group_id, entry.entry_id)] ?? {}, field) ||
            invalidInputs[key]
          )
            editedFields.add(key)
        }
      }
      nextRawInputs = {
        ...hydrated.rawInputs,
        ...Object.fromEntries(Object.entries(rawInputs).filter(([key]) => editedFields.has(key))),
      }
      nextInvalidInputs = Object.fromEntries(
        Object.entries(invalidInputs).filter(([key]) => existingFields.has(key)),
      )
    } else {
      nextRawInputs = hydrated.rawInputs
      nextInvalidInputs = {}
    }
    if (!(keyChanged && sameContext && saveStatus === 'error')) {
      if (saveStatus !== 'saved' || (keyChanged && !sameContext)) nextSaveStatus = 'idle'
      nextSaveError = ''
    }
  }
  return {
    synced: { key: detailKey, drafts: draftsFingerprint },
    draftMap: nextDraftMap,
    rawInputs: nextRawInputs,
    invalidInputs: nextInvalidInputs,
    pendingLocalDraftFingerprint: nextFingerprint,
    preserveDraftRevisions: nextRevisions,
    preserveDraftSnapshots: nextSnapshots,
    saveStatus: nextSaveStatus,
    saveError: nextSaveError,
  }
}
