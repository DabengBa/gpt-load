import { useEffect, useImperativeHandle, useMemo, useRef, useState, type JSX } from 'react'

import {
  isReasoningEffort,
  reasoningEffortValues,
  type ModelRouteScheduleEntryDto,
  type ModelRouteScheduleGroupDto,
} from '@shared/control/resources/model-route-schedule'
import type { ReasoningEffortDto } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'
import type { ScheduleDrafts } from '@shared/routing/monitor-route'
import { formatLocalInstant } from '@shared/lib/format'

import { useT } from '../../app/i18n'
import {
  buildHydration,
  cloneDrafts,
  configuredValue,
  draftFingerprint,
  draftKey,
  effectiveValue,
  EMPTY_DETAIL_KEY,
  fieldKey,
  hasOwn,
  isValidValue,
  revealScheduleRow,
  rowKey,
  scheduleRows,
  withoutMapValue,
  withoutSetValue,
  type DetailKey,
  type Draft,
  type EditableField,
} from './schedule-detail-model'
import { createScheduleProbeActions } from './schedule-probe-actions'
import { useScheduleWriteController } from './useScheduleWriteController'
import { SchedulePanelDetailView } from './SchedulePanelDetailView'
import { useScheduleRowProjection } from './useScheduleRowProjection'

import type {
  SchedulePanelDetailLabels,
  SchedulePanelDetailProps,
} from './schedule-panel-detail-types'
export type {
  SchedulePanelDetailLabels,
  SchedulePanelDetailProps,
  SchedulePanelDetailHandle,
} from './schedule-panel-detail-types'

export function SchedulePanelDetail({
  ref,
  contextControl,
  detail,
  loading = false,
  error = '',
  stale = false,
  labels = {},
  locale = 'en-US',
  selectedRow,
  sourceGroupId,
  drafts = {},
  onRefresh,
  onSaved,
  onRecovered,
  onProbe,
  onProbeAll,
  onOpenPrice,
  onDraftChange,
  onRowChange,
}: SchedulePanelDetailProps): JSX.Element {
  const t = useT()

  function text(key: keyof SchedulePanelDetailLabels): string {
    const value = labels[key]
    return typeof value === 'string' && value !== ''
      ? value
      : t(`monitor.schedule.detail.${key}` as MessageId)
  }

  const rows = useMemo(() => scheduleRows(detail), [detail])
  const countFormatter = useMemo(() => new Intl.NumberFormat(locale), [locale])
  const rateFormatter = useMemo(
    () =>
      new Intl.NumberFormat(locale, {
        style: 'percent',
        minimumFractionDigits: 1,
        maximumFractionDigits: 1,
      }),
    [locale],
  )

  const [draftMap, setDraftMap] = useState<Record<string, Draft>>(
    () => buildHydration(scheduleRows(detail), drafts).draftMap,
  )

  const [rawInputs, setRawInputs] = useState<Record<string, string>>(
    () => buildHydration(scheduleRows(detail), drafts).rawInputs,
  )
  const [invalidInputs, setInvalidInputs] = useState<Record<string, boolean>>({})
  const [pendingLocalDraftFingerprint, setPendingLocalDraftFingerprint] = useState<
    string | undefined
  >(undefined)
  const [probeScopeOpen, setProbeScopeOpen] = useState(false)
  const [menuRow, setMenuRow] = useState<string | null>(null)
  const [pendingProbe, setPendingProbe] = useState<{
    groupId: number
    modelId: string
  } | null>(null)

  const scheduleTableRef = useRef<HTMLDivElement | null>(null)
  const mountedRef = useRef(true)
  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])
  const currentDetailRef = useRef(detail)
  useEffect(() => {
    currentDetailRef.current = detail
  }, [detail])
  const callbacksRef = useRef({
    onDraftChange,
    onRowChange,
  })
  useEffect(() => {
    callbacksRef.current = { onDraftChange, onRowChange }
  })

  const dirtyRef = useRef(false)
  const write = useScheduleWriteController({ detail, mountedRef, currentDetailRef, dirtyRef, t })
  const {
    pending,
    saveError,
    recovering,
    writeBlocks,
    optimisticEnabled,
    saveStatus,
    preserveDraftRevisions,
    preserveDraftSnapshots,
    staleDraftRef,
    setPreserveDraftRevisions,
    setPreserveDraftSnapshots,
    setSaveStatus,
    setSaveError,
    toggleEntryEnabled: toggleWrite,
    save: saveWrite,
    recover: recoverWrite,
  } = write

  const detailKey: DetailKey =
    detail === undefined
      ? EMPTY_DETAIL_KEY
      : [detail.snapshot_revision, detail.external_model, detail.protocol]
  const draftsFingerprint = draftFingerprint(drafts)
  const [synced, setSynced] = useState<{ key: DetailKey; drafts: string }>(() => ({
    key: detailKey,
    drafts: draftsFingerprint,
  }))

  // Classic watch(immediate) on [snapshot_revision, external_model, protocol]
  // plus the deep watch on `drafts`, replayed as a render-time adjustment so
  // controlled inputs never paint stale values. Watch A runs first, then B.
  const keyChanged =
    synced.key[0] !== detailKey[0] ||
    synced.key[1] !== detailKey[1] ||
    synced.key[2] !== detailKey[2]
  const draftsChanged = synced.drafts !== draftsFingerprint
  if (keyChanged || draftsChanged) {
    let nextRevisions = preserveDraftRevisions
    let nextSnapshots = preserveDraftSnapshots
    let nextFingerprint: string | undefined = pendingLocalDraftFingerprint
    let hydrationSource: ScheduleDrafts | null = null
    if (keyChanged) {
      const previousRevision = synced.key[0]
      const sameContext = synced.key[1] === detailKey[1] && synced.key[2] === detailKey[2]
      if (sameContext && previousRevision !== 0 && previousRevision !== detailKey[0]) {
        if (nextRevisions.has(previousRevision)) {
          nextRevisions = withoutSetValue(nextRevisions, previousRevision)
          const snapshot = nextSnapshots.get(previousRevision) ?? drafts
          nextSnapshots = withoutMapValue(nextSnapshots, previousRevision)
          hydrationSource = snapshot
        } else {
          // A newer observation is not an instruction to discard local edits.
          hydrationSource = draftMap
        }
      } else {
        hydrationSource = drafts
      }
      nextFingerprint = undefined
    }
    // Watch B runs after A: the consume branch clears the pending fingerprint
    // and the hydrate branch clears it too, so either way it ends cleared.
    if (draftsChanged) {
      if (nextFingerprint !== draftsFingerprint) hydrationSource = drafts
      nextFingerprint = undefined
    }
    if (hydrationSource !== null) {
      const hydrated = buildHydration(rows, hydrationSource)
      setDraftMap(hydrated.draftMap)
      const sameContext = synced.key[1] === detailKey[1] && synced.key[2] === detailKey[2]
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
        setRawInputs({
          ...hydrated.rawInputs,
          ...Object.fromEntries(Object.entries(rawInputs).filter(([key]) => editedFields.has(key))),
        })
        setInvalidInputs(
          Object.fromEntries(
            Object.entries(invalidInputs).filter(([key]) => existingFields.has(key)),
          ),
        )
      } else {
        setRawInputs(hydrated.rawInputs)
        setInvalidInputs({})
      }
      if (!(keyChanged && sameContext && saveStatus === 'error')) {
        if (saveStatus !== 'saved' || (keyChanged && !sameContext)) setSaveStatus('idle')
        setSaveError('')
      }
    }
    if (nextRevisions !== preserveDraftRevisions) {
      setPreserveDraftRevisions(nextRevisions)
    }
    if (nextSnapshots !== preserveDraftSnapshots) {
      setPreserveDraftSnapshots(nextSnapshots)
    }
    if (nextFingerprint !== pendingLocalDraftFingerprint) {
      setPendingLocalDraftFingerprint(nextFingerprint)
    }
    setSynced({ key: detailKey, drafts: draftsFingerprint })
  }

  // Row-resolution watch on [detail, sourceGroupId, selectedRow] — the classic
  // watch has no immediate flag, so mounting with a loaded detail does not
  // resolve a row.
  const rowWatchMountedRef = useRef(false)
  useEffect(() => {
    if (!rowWatchMountedRef.current) {
      rowWatchMountedRef.current = true
      return
    }
    if (detail === undefined || sourceGroupId === undefined) return
    const rowsByKey = new Map(
      rows.map((row) => [rowKey(row.group.group_id, row.entry.entry_id), row] as const),
    )
    if (selectedRow !== undefined) {
      if (rowsByKey.has(selectedRow)) {
        revealScheduleRow(scheduleTableRef.current, selectedRow)
        return
      }
      callbacksRef.current.onRowChange(undefined)
      return
    }
    const externalModel = detail.external_model ?? ''
    const target = rows.find(
      ({ group, entry }) =>
        group.group_id === sourceGroupId &&
        (entry.alias === externalModel || entry.model_id === externalModel),
    )
    if (target !== undefined) {
      callbacksRef.current.onRowChange(rowKey(target.group.group_id, target.entry.entry_id))
    }
  }, [detail, sourceGroupId, selectedRow, rows])

  const invalid =
    Object.values(invalidInputs).some(Boolean) ||
    Object.values(draftMap).some(
      (draft) => hasOwn(draft, 'concurrency_limit') && draft.concurrency_limit === null,
    )
  const dirty = Object.keys(draftMap).length > 0 || invalid
  useEffect(() => {
    dirtyRef.current = dirty
  }, [dirty])
  const hasScheduleDraft = Object.values(draftMap).some(
    (draft) => hasOwn(draft, 'weight') || hasOwn(draft, 'priority'),
  )

  const { probeScopes, previewShares } = useScheduleRowProjection(
    rows,
    detail,
    draftMap,
    optimisticEnabled,
    hasScheduleDraft,
  )

  const observed = detail?.observed_at_ms
  const observedLabel =
    observed === undefined ? '' : `${text('observedAt')} ${formatLocalInstant(observed, locale)}`

  function entryEnabled(groupID: number, entry: ModelRouteScheduleEntryDto): boolean {
    return optimisticEnabled.get(rowKey(groupID, entry.entry_id)) ?? entry.enabled
  }

  function formatCount(value: number): string {
    return countFormatter.format(value)
  }

  function formatRate(value: number): string {
    return rateFormatter.format(value)
  }

  function entryReasoningValue(
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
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
    entry: ModelRouteScheduleEntryDto,
  ): {
    value: string
    label: string
  }[] {
    const effective = entry.reasoning.effective
    const inheritLabel = effective === null ? text('inherit') : `${text('inherit')} · ${effective}`
    const values =
      group.channel_id === 'gemini' || group.channel_id === 'google_vertex'
        ? reasoningEffortValues.filter((value) => value !== 'none')
        : reasoningEffortValues
    return [{ value: '', label: inheritLabel }, ...values.map((value) => ({ value, label: value }))]
  }

  function setEntryReasoning(
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    value: string,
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
    setDraftMap(nextDraftMap)
    setSaveStatus('idle')
    emitDraftChange(nextDraftMap)
  }

  function inputValue(
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    field: EditableField,
  ): string {
    const key = fieldKey(groupID, entry.entry_id, field)
    const raw = rawInputs[key]
    if (raw !== undefined) return raw
    const value = draftMap[draftKey(groupID, entry.entry_id)]?.[field]
    return value === null || value === undefined
      ? String(effectiveValue(entry, field))
      : String(value)
  }

  function emitDraftChange(source: ScheduleDrafts): void {
    if (preserveDraftRevisions.size > 0) {
      setPreserveDraftSnapshots((previous) => {
        let next = previous
        for (const revision of preserveDraftRevisions) {
          next = new Map(next).set(revision, cloneDrafts(source))
        }
        return next
      })
    }
    setPendingLocalDraftFingerprint(draftFingerprint(source))
    onDraftChange(source)
  }

  function setDraftValue(
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    field: EditableField,
    value: number | null,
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
    setDraftMap(nextDraftMap)
    emitDraftChange({ ...nextDraftMap })
    onRowChange(key)
  }

  function setInput(
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    field: EditableField,
    value: string,
  ): void {
    setSaveStatus('idle')
    const key = fieldKey(groupID, entry.entry_id, field)
    setRawInputs((previous) => ({ ...previous, [key]: value }))
    setInvalidInputs((previous) => {
      if (!hasOwn(previous, key)) return previous
      const next = { ...previous }
      delete next[key]
      return next
    })
    if (value.trim() === '') {
      setDraftValue(groupID, entry, field, null)
      return
    }
    const parsed = Number(value)
    if (!/^\d+$/.test(value.trim()) || !isValidValue(field, parsed)) {
      setInvalidInputs((previous) => ({ ...previous, [key]: true }))
      if (field === 'concurrency_limit') setDraftValue(groupID, entry, field, null)
      return
    }
    setDraftValue(groupID, entry, field, parsed)
  }

  function resetDrafts(): void {
    setDraftMap({})

    setRawInputs({})
    setInvalidInputs({})
    setSaveStatus('idle')
    setSaveError('')
  }

  function discard(): void {
    staleDraftRef.current = false
    resetDrafts()
    emitDraftChange({})
  }

  function shareValue(groupID: number, entry: ModelRouteScheduleEntryDto): number {
    if (!entryEnabled(groupID, entry)) return 0
    return previewShares.get(rowKey(groupID, entry.entry_id)) ?? entry.configured_share
  }

  function breakerRecoveryLabel(entry: ModelRouteScheduleEntryDto): string {
    const breaker = entry.circuit_breaker.effective
    const parts: string[] = []
    if (breaker.blacklist_threshold !== null) {
      parts.push(`${text('breakerThreshold')} ${breaker.blacklist_threshold}`)
    }
    if (breaker.cooldown_seconds !== null) {
      parts.push(`${text('breakerCooldown')} ${breaker.cooldown_seconds}s`)
    }
    if (entry.runtime.cooldown_until_ms !== null) {
      parts.push(
        `${text('cooldownUntil')}: ${formatLocalInstant(entry.runtime.cooldown_until_ms, locale)}`,
      )
    }
    if (entry.runtime.blacklist_release_at_ms !== null) {
      parts.push(
        `${text('scheduledReleaseAt')}: ${formatLocalInstant(entry.runtime.blacklist_release_at_ms, locale)}`,
      )
    }
    return parts.join(' · ')
  }

  const {
    requestProbe,
    confirmSingleProbe,
    handleSingleProbeOpen,
    probeVisibleRows,
    confirmProbeAll,
    confirmProbeEnabled,
  } = createScheduleProbeActions({
    pendingProbe,
    setPendingProbe,
    probeScopes,
    setProbeScopeOpen,
    onProbe,
    onProbeAll,
  })

  const save = (): Promise<boolean> =>
    saveWrite(
      detail,
      draftMap,
      invalid,
      dirty,
      resetDrafts,
      emitDraftChange,
      onSaved,
      onRefresh,
      (key) => text(key),
    )
  useImperativeHandle(ref, () => ({ save, discard, invalid, pending }))

  return (
    <SchedulePanelDetailView
      t={t}
      text={text}
      contextControl={contextControl}
      detail={detail}
      loading={loading}
      error={error}
      stale={stale}
      labels={labels}
      selectedRow={selectedRow}
      draftMap={draftMap}
      invalidInputs={invalidInputs}
      saveStatus={saveStatus}
      saveError={saveError}
      pending={pending}
      recovering={recovering}
      writeBlocks={writeBlocks}

      probeScopes={probeScopes}
      probeScopeOpen={probeScopeOpen}
      pendingProbe={pendingProbe}
      menuRow={menuRow}
      observedLabel={observedLabel}
      rows={rows}
      scheduleTableRef={scheduleTableRef}
      dirty={dirty}
      invalid={invalid}
      setProbeScopeOpen={setProbeScopeOpen}
      setMenuRow={setMenuRow}
      onRefresh={onRefresh}
      onRowChange={onRowChange}
      discard={discard}
      save={() => {
        void save()
      }}
      entryEnabled={entryEnabled}
      shareValue={shareValue}
      formatCount={formatCount}
      formatRate={formatRate}
      inputValue={inputValue}
      setInput={setInput}
      entryReasoningValue={entryReasoningValue}
      reasoningOptionsFor={reasoningOptionsFor}
      setEntryReasoning={setEntryReasoning}
      breakerRecoveryLabel={breakerRecoveryLabel}
      toggleEntryEnabled={(gid, entry, next) => {
        void toggleWrite(gid, entry, next, draftMap, (key) => text(key), onSaved, onRefresh)
      }}
      recover={(gid, entry) => {
        void recoverWrite(gid, entry, (key) => text(key), onRecovered)
      }}
      requestProbe={requestProbe}
      confirmSingleProbe={confirmSingleProbe}
      handleSingleProbeOpen={handleSingleProbeOpen}
      probeVisibleRows={probeVisibleRows}
      confirmProbeAll={confirmProbeAll}
      confirmProbeEnabled={confirmProbeEnabled}
      onOpenPrice={onOpenPrice}
    />
  )
}
