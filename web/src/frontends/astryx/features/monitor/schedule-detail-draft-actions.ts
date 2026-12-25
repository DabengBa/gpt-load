import {
  isReasoningEffort,
  reasoningEffortValues,
  type ModelRouteScheduleEntryDto,
  type ModelRouteScheduleGroupDto,
} from '@shared/control/resources/model-route-schedule'
import type { ReasoningEffortDto } from '@shared/control/types'
import type { ScheduleDrafts } from '@shared/routing/monitor-route'

import {
  cloneDrafts,
  configuredValue,
  draftFingerprint,
  draftKey,
  effectiveValue,
  fieldKey,
  hasOwn,
  isValidValue,
  type Draft,
  type EditableField,
} from './schedule-detail-model'

import type { MutableRefObject } from 'react'

type EmitDraftChangeDeps = Pick<
  DraftActionState,
  'preserveDraftRevisions' | 'setPreserveDraftSnapshots' | 'emitDraftChange'
>

export type DraftActions = {
  emitDraftChange: (source: ScheduleDrafts) => void
  resetDrafts: () => void
  discard: () => void
  entryReasoningValue: (
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
  ) => ReasoningEffortDto | ''
  reasoningOptionsFor: (
    group: ModelRouteScheduleGroupDto,
    entry: ModelRouteScheduleEntryDto,
  ) => { value: string; label: string }[]
  inputValue: (groupID: number, entry: ModelRouteScheduleEntryDto, field: EditableField) => string
  setEntryReasoning: (groupID: number, entry: ModelRouteScheduleEntryDto, value: string) => void
  setInput: (
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    field: EditableField,
    value: string,
  ) => void
}

export function useScheduleDraftActions(
  state: DraftActionState & {
    staleDraftRef: MutableRefObject<boolean>
    text: (key: 'inherit') => string
  },
): DraftActions {
  const {
    draftMap,
    rawInputs,
    setDraftMap,
    setRawInputs,
    setInvalidInputs,
    setSaveStatus,
    setSaveError,
    setPendingLocalDraftFingerprint,
    staleDraftRef,
    text,
  } = state

  function resetDrafts(): void {
    setDraftMap({})
    setRawInputs(() => ({}))
    setInvalidInputs(() => ({}))
    setSaveStatus('idle')
    setSaveError('')
  }

  function emitDraftChange(source: ScheduleDrafts): void {
    setPendingLocalDraftFingerprint(draftFingerprint(source))
    emitDraftChangeWithSnapshots(source, state)
  }

  const deps = { ...state, emitDraftChange }

  return {
    emitDraftChange,
    resetDrafts,
    discard() {
      staleDraftRef.current = false
      resetDrafts()
      emitDraftChange({})
    },
    entryReasoningValue: (groupID, entry) => entryReasoningValue(groupID, entry, draftMap),
    reasoningOptionsFor(group, entry) {
      return reasoningOptionsFor(group, entry.reasoning.effective, text('inherit'))
    },
    inputValue(groupID, entry, field) {
      return inputValue(groupID, entry, field, draftMap, rawInputs)
    },
    setEntryReasoning: (groupID, entry, value) =>
      updateEntryReasoning(groupID, entry, value, draftMap, deps),
    setInput: (groupID, entry, field, value) =>
      setInput(groupID, entry, field, value, draftMap, deps),
  }
}

export type DraftActionState = {
  draftMap: Record<string, Draft>
  rawInputs: Record<string, string>
  invalidInputs: Record<string, boolean>
  preserveDraftRevisions: ReadonlySet<number>
  setDraftMap: (value: Record<string, Draft>) => void
  setRawInputs: (update: (previous: Record<string, string>) => Record<string, string>) => void
  setInvalidInputs: (update: (previous: Record<string, boolean>) => Record<string, boolean>) => void
  setPreserveDraftSnapshots: (
    update: (previous: ReadonlyMap<number, ScheduleDrafts>) => ReadonlyMap<number, ScheduleDrafts>,
  ) => void
  setSaveStatus: (status: 'idle' | 'saved' | 'error') => void
  setSaveError: (error: string) => void
  emitDraftChange: (source: ScheduleDrafts) => void
  setPendingLocalDraftFingerprint: (fingerprint: string | undefined) => void
  onRowChange: (rowKeyValue: string | undefined) => void
}

function entryReasoningValue(
  groupID: number,
  entry: ModelRouteScheduleEntryDto,
  draftMap: Record<string, Draft>,
): ReasoningEffortDto | '' {
  const key = draftKey(groupID, entry.entry_id)
  return hasOwn(draftMap[key] ?? {}, 'reasoning_effort')
    ? (draftMap[key]?.reasoning_effort ?? '')
    : (entry.reasoning.configured ?? '')
}

// Unconfigured entries fold the effective value into the option label: the
// cell has a single line, so the operator can see where the effective
// reasoning effort comes from without opening the menu.
function reasoningOptionsFor(
  group: ModelRouteScheduleGroupDto,
  effective: ReasoningEffortDto | null,
  inheritLabel: string,
): { value: string; label: string }[] {
  const excludeNone = group.channel_id === 'gemini' || group.channel_id === 'google_vertex'
  const values = excludeNone
    ? reasoningEffortValues.filter((value) => value !== 'none')
    : reasoningEffortValues
  const inheritText = effective === null ? inheritLabel : `${inheritLabel} · ${effective}`
  return [{ value: '', label: inheritText }, ...values.map((value) => ({ value, label: value }))]
}

function inputValue(
  groupID: number,
  entry: ModelRouteScheduleEntryDto,
  field: EditableField,
  draftMap: Record<string, Draft>,
  rawInputs: Record<string, string>,
): string {
  const key = fieldKey(groupID, entry.entry_id, field)
  const raw = rawInputs[key]
  if (raw !== undefined) return raw
  const value = draftMap[draftKey(groupID, entry.entry_id)]?.[field]
  return value === null || value === undefined
    ? String(effectiveValue(entry, field))
    : String(value)
}

function updateEntryReasoning(
  groupID: number,
  entry: ModelRouteScheduleEntryDto,
  value: string,
  draftMap: Record<string, Draft>,
  deps: Pick<DraftActionState, 'setDraftMap' | 'setSaveStatus' | 'emitDraftChange'>,
): void {
  if (value !== '' && !isReasoningEffort(value)) return
  const next: ReasoningEffortDto | null = value === '' ? null : value
  const key = draftKey(groupID, entry.entry_id)
  const nextDraftMap = { ...draftMap }
  const draft = { ...nextDraftMap[key] }
  if (next === entry.reasoning.configured) delete draft.reasoning_effort
  else draft.reasoning_effort = next
  if (Object.keys(draft).length === 0) delete nextDraftMap[key]
  else nextDraftMap[key] = draft
  deps.setDraftMap(nextDraftMap)
  deps.setSaveStatus('idle')
  deps.emitDraftChange(nextDraftMap)
}

function setDraftValue(
  groupID: number,
  entry: ModelRouteScheduleEntryDto,
  field: EditableField,
  value: number | null,
  draftMap: Record<string, Draft>,
  deps: Pick<DraftActionState, 'setDraftMap' | 'emitDraftChange' | 'onRowChange'>,
): void {
  const key = draftKey(groupID, entry.entry_id)
  const baseline = configuredValue(entry, field)
  const effective = effectiveValue(entry, field)
  const sameAsServer = value !== null && value === (baseline ?? effective)
  const nextDraftMap = { ...draftMap }
  const draft: Draft = { ...nextDraftMap[key] }
  if (value === null) draft[field] = null
  else if (sameAsServer) delete draft[field]
  else draft[field] = value
  if (Object.keys(draft).length === 0) delete nextDraftMap[key]
  else nextDraftMap[key] = draft
  deps.setDraftMap(nextDraftMap)
  deps.emitDraftChange({ ...nextDraftMap })
  deps.onRowChange(key)
}

function setInput(
  groupID: number,
  entry: ModelRouteScheduleEntryDto,
  field: EditableField,
  value: string,
  draftMap: Record<string, Draft>,
  deps: Pick<
    DraftActionState,
    | 'setDraftMap'
    | 'setRawInputs'
    | 'setInvalidInputs'
    | 'setSaveStatus'
    | 'emitDraftChange'
    | 'onRowChange'
  >,
): void {
  deps.setSaveStatus('idle')
  const key = fieldKey(groupID, entry.entry_id, field)
  deps.setRawInputs((previous) => ({ ...previous, [key]: value }))
  deps.setInvalidInputs((previous) => {
    if (!hasOwn(previous, key)) return previous
    const next = { ...previous }
    delete next[key]
    return next
  })
  if (value.trim() === '') {
    setDraftValue(groupID, entry, field, null, draftMap, deps)
    return
  }
  const parsed = Number(value)
  if (!/^\d+$/.test(value.trim()) || !isValidValue(field, parsed)) {
    deps.setInvalidInputs((previous) => ({ ...previous, [key]: true }))
    if (field === 'concurrency_limit') setDraftValue(groupID, entry, field, null, draftMap, deps)
    return
  }
  setDraftValue(groupID, entry, field, parsed, draftMap, deps)
}

function emitDraftChangeWithSnapshots(source: ScheduleDrafts, deps: EmitDraftChangeDeps): void {
  if (deps.preserveDraftRevisions.size > 0) {
    deps.setPreserveDraftSnapshots((previous) => {
      let next = previous
      for (const revision of deps.preserveDraftRevisions) {
        next = new Map(next).set(revision, cloneDrafts(source))
      }
      return next
    })
  }
  deps.emitDraftChange(source)
}
