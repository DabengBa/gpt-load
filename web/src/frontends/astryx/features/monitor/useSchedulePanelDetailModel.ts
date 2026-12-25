import { useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react'

import type { ModelRouteScheduleEntryDto } from '@shared/control/resources/model-route-schedule'
import type { MessageId } from '@shared/i18n/message-ids'
import { formatLocalInstant } from '@shared/lib/format'

import { useT } from '../../app/i18n'
import {
  buildHydration,
  draftFingerprint,
  EMPTY_DETAIL_KEY,
  hasOwn,
  revealScheduleRow,
  rowKey,
  scheduleRows,
  type DetailKey,
  type Draft,
} from './schedule-detail-model'
import { useScheduleDraftActions } from './schedule-detail-draft-actions'
import { createScheduleProbeActions } from './schedule-probe-actions'
import { scheduleDraftSync } from './schedule-draft-sync'
import { useScheduleWriteController } from './useScheduleWriteController'
import { useScheduleRowProjection } from './useScheduleRowProjection'

import type {
  SchedulePanelDetailLabels,
  SchedulePanelDetailProps,
} from './schedule-panel-detail-types'

import type { SchedulePanelDetailViewProps } from './SchedulePanelDetailView'

export function useSchedulePanelDetailModel(
  props: SchedulePanelDetailProps,
): SchedulePanelDetailViewProps {
  const {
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
  } = props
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
  // Synchronize before paint so an old draft never appears on the next model.
  const next = scheduleDraftSync({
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
    saveError,
    synced,
  })
  if (next) {
    setDraftMap(next.draftMap)
    setRawInputs(next.rawInputs)
    setInvalidInputs(next.invalidInputs)
    setPendingLocalDraftFingerprint(next.pendingLocalDraftFingerprint)
    write.setPreserveDraftRevisions(next.preserveDraftRevisions)
    write.setPreserveDraftSnapshots(next.preserveDraftSnapshots)
    write.setSaveStatus(next.saveStatus)
    write.setSaveError(next.saveError)
    setSynced(next.synced)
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

  const {
    emitDraftChange,
    resetDrafts,
    discard,
    entryReasoningValue,
    reasoningOptionsFor,
    inputValue,
    setEntryReasoning,
    setInput,
  } = useScheduleDraftActions({
    draftMap,
    rawInputs,
    invalidInputs,
    preserveDraftRevisions,
    setDraftMap,
    setRawInputs,
    setInvalidInputs,
    setPreserveDraftSnapshots,
    setSaveStatus,
    setSaveError,
    staleDraftRef,
    text,
    setPendingLocalDraftFingerprint,
    emitDraftChange: onDraftChange,
    onRowChange,
  })

  function shareValue(groupID: number, entry: ModelRouteScheduleEntryDto): number {
    if (!entryEnabled(groupID, entry)) return 0
    return previewShares.get(rowKey(groupID, entry.entry_id)) ?? entry.configured_share
  }

  function breakerRecoveryLabel(entry: ModelRouteScheduleEntryDto): string {
    const breaker = entry.circuit_breaker.effective
    const parts: string[] = []
    if (breaker.blacklist_threshold !== null)
      parts.push(`${text('breakerThreshold')} ${breaker.blacklist_threshold}`)
    if (breaker.cooldown_seconds !== null)
      parts.push(`${text('breakerCooldown')} ${breaker.cooldown_seconds}s`)
    if (entry.runtime.cooldown_until_ms !== null)
      parts.push(
        `${text('cooldownUntil')}: ${formatLocalInstant(entry.runtime.cooldown_until_ms, locale)}`,
      )
    if (entry.runtime.blacklist_release_at_ms !== null)
      parts.push(
        `${text('scheduledReleaseAt')}: ${formatLocalInstant(entry.runtime.blacklist_release_at_ms, locale)}`,
      )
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

  return {
    t,
    text,
    contextControl,
    detail,
    loading,
    error,
    stale,
    labels,
    selectedRow,
    draftMap,
    invalidInputs,
    saveStatus,
    saveError,
    pending,
    recovering,
    writeBlocks,
    probeScopes,
    probeScopeOpen,
    pendingProbe,
    menuRow,
    observedLabel,
    rows,
    scheduleTableRef,
    dirty,
    invalid,
    setProbeScopeOpen,
    setMenuRow,
    onRefresh,
    onRowChange,
    discard,
    save: () => {
      void save()
    },
    entryEnabled,
    shareValue,
    formatCount,
    formatRate,
    inputValue,
    setInput,
    entryReasoningValue,
    reasoningOptionsFor,
    setEntryReasoning,
    breakerRecoveryLabel,
    toggleEntryEnabled: (gid, entry, next) => {
      void toggleWrite(gid, entry, next, draftMap, (key) => text(key), onSaved, onRefresh)
    },
    recover: (gid, entry) => {
      void recoverWrite(gid, entry, (key) => text(key), onRecovered)
    },
    requestProbe,
    confirmSingleProbe,
    handleSingleProbeOpen,
    probeVisibleRows,
    confirmProbeAll,
    confirmProbeEnabled,
    onOpenPrice,
  }
}
