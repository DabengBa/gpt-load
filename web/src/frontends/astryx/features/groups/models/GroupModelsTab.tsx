import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useRouterState } from '@tanstack/react-router'
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react'

import { ApiError, RequestCancelledError } from '@shared/http/errors'
import { channelsQueryOptions } from '@shared/control/resources/channels'
import {
  cacheGroupModels,
  discoverGroupModels,
  groupModelsQueryOptions,
  invalidateGroupModelDependents,
  replaceGroupModelsResource,
  type GroupModelsDto,
  type ModelDiscoveryBaseURLSuggestion,
} from '@shared/control/resources/groups'
import type { ModelCandidate } from '@shared/control/resources/providers'
import type {
  ModelAliasEditorLabels,
  ModelDiscoveryDrawerLabels,
} from '@shared/domain/models/model-draft'
import {
  appendSelectedCandidates,
  clientModel,
  mergeCandidateMetadata,
  readModelNameConflicts,
} from '@shared/domain/models/model-draft'
import {
  createModelSyncDiff,
  createModelDraft,
  findModelNameConflicts,
  normalizedModels,
  reconcileUncertainModels,
  syncedModels,
  type ModelDraftItem,
  type ModelNameConflict,
  type ModelSyncMode,
} from '@shared/domain/groups/models/model-diff'
import { parseGroupModelsRouteQuery } from '@shared/routing/group-detail-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import { pagePath } from '@shared/routing/page-routes'

import { useStableLoading } from '../../../app/collection-loading'
import { useT } from '../../../app/i18n'
import { stringifySharedRouteSearch } from '../../../app/search-codec'
import { useAppServices } from '../../../app/services'
import { useTransientFlag } from '../../../app/use-transient-flag'
import { useUnsavedChanges } from '../../../app/use-unsaved-changes'

import type { GroupEditorState, GroupModelsEditorHandle } from '../editor-handles'
import type { ModelAliasEditorHandle } from '../../models/ModelAliasEditor'
import { analyzeModelDraft } from './model-editor-analysis'
import { buildAliasEditorLabels } from './model-editor-labels'
import { GroupModelsTabView } from './GroupModelsTabView'
import { buildDiscoveryDrawerLabels } from './group-model-discovery-labels'
import { useGroupModelProbe } from './use-group-model-probe'
import { useGroupModelEditorReport } from './use-group-model-editor-report'
import { useGroupModelRoute } from './use-group-model-route'
import './group-model-rows.css'

/**
 * Classic features/groups/models/GroupModelsTab.vue — model list editor with
 * discovery drawer, probe dialog, sync dialog and unified-mode save reporting.
 */
export function GroupModelsTab({
  groupId,
  channelId,
  scheduleChannelId = channelId,
  enabled = true,
  unified = false,
  blocked = false,
  onStateChange,
  ref,
}: {
  groupId: number
  channelId: string
  scheduleChannelId?: string
  enabled?: boolean
  unified?: boolean
  blocked?: boolean
  onStateChange(state: GroupEditorState): void
  ref?: Ref<GroupModelsEditorHandle>
}) {
  const t = useT()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()

  const rawSearch = useRouterState({
    select: (state) => state.location.search as SharedRouteQuery,
  })
  const routeState = parseGroupModelsRouteQuery(rawSearch)
  const query = useQuery(groupModelsQueryOptions(apiClient, groupId))
  const channelsQuery = useQuery(channelsQueryOptions(apiClient, ''))
  const supportsModelDiscovery =
    channelsQuery.data?.items.find(({ channel_id }) => channel_id === channelId)?.capabilities
      .model_discovery === true
  const initialLoading = useStableLoading(query.isPending && query.data === undefined)
  const queryRefreshing = query.data !== undefined && query.isFetching

  const [saved, setSaved] = useState<ModelDraftItem[]>([])
  const [draft, setDraft] = useState<ModelDraftItem[]>([])
  const [pending, setPending] = useState<'discover' | 'save' | 'sync' | null>(null)
  const [discoveryError, setDiscoveryError] = useState('')
  const [discoveryBaseURLSuggestion, setDiscoveryBaseURLSuggestion] =
    useState<ModelDiscoveryBaseURLSuggestion>()
  const [discoveryReady, setDiscoveryReady] = useState(false)
  const [saveError, setSaveError] = useState('')
  const [recovery, setRecovery] = useState<'checking' | 'ready' | 'failed' | 'conflict' | null>(
    null,
  )
  const recoveryOperationRef = useRef<'sync' | 'save'>('save')
  const [serverConflicts, setServerConflicts] = useState<ModelNameConflict[]>([])
  const drawerOpen = routeState.discoveryOpen
  const savedModelIDByKey = new Map<number, string>()
  for (const item of saved) savedModelIDByKey.set(item.key, item.id.trim())

  const {
    dialogs: probeDialogs,
    supportsModelFingerprint,
    nativeProbeProtocols,
    probeProtocolOptions,
    probeProtocol,
    setProbeProtocol,
    probePending,
    probeRowTarget,
    probeRow,
    fingerprintRowTarget,
    fingerprintRunning,
    fingerprintRow,
  } = useGroupModelProbe({
    groupId,
    channelId,
    enabled,
    channels: channelsQuery.data,
    savedModelIDByKey,
  })

  // 调度跳转：带上对外模型/别名、来源分组与 entry 定位，让调度页精确高亮对应行；
  // entry 标识缺失时仅带来源分组，由调度页在详情加载后按模型/别名解析首行。
  function scheduleHrefFor(item: ModelDraftItem): string {
    const search: Record<string, string> = {
      schedule_model: clientModel(item) || item.name || item.id,
      schedule_group: String(groupId),
    }
    const entryID = item.entry_id?.trim()
    if (entryID) search.schedule_row = `${groupId}:${entryID}`
    return `${pagePath('schedule')}${stringifySharedRouteSearch(search)}`
  }

  const modelEditorRef = useRef<ModelAliasEditorHandle>(null)
  const [emptyConfirmOpen, setEmptyConfirmOpen] = useState(false)
  const emptyCombinedActionRef = useRef<(() => void) | null>(null)
  const combinedRecoveryRef = useRef(false)
  const [candidates, setCandidates] = useState<ModelCandidate[]>([])
  const [syncDialogOpen, setSyncDialogOpen] = useState(false)
  const [syncMode, setSyncMode] = useState<ModelSyncMode>('full')
  const [syncError, setSyncError] = useState('')
  const {
    value: savedFeedback,
    clear: clearSavedFeedback,
    show: showSavedFeedback,
  } = useTransientFlag(1_600)
  const nextKeyRef = useRef(1)
  const controllerRef = useRef<AbortController | undefined>(undefined)

  const operationBlocked = pending !== null || blocked
  const analysis = analyzeModelDraft({
    saved,
    draft,
    serverConflicts,
    saveError,
    operationBlocked,
    t,
  })
  const { conflicts, dirty, empty, canSave, saveBarError, invalidRowCount } = analysis
  const savePending = pending === 'save' || pending === 'sync'

  const pendingPricingCount = draft.filter((item) => item.pricing_status === 'pending').length
  const currentModelIDs = draft.map((item) => item.id.trim()).filter(Boolean)
  const knownPricingStatusByID = new Map(
    saved.map((item) => [item.id, item.pricing_status] as const),
  )
  const syncDiff = createModelSyncDiff(saved, candidates)
  const syncRequestModels = syncedModels(saved, syncDiff, syncMode)
  const syncConflicts = findModelNameConflicts(syncRequestModels)
  const syncChangeCount =
    (syncMode === 'cleanup' ? 0 : syncDiff.additions.length) +
    (syncMode === 'add' ? 0 : syncDiff.removals.length)
  const syncDisabled = !discoveryReady || dirty || operationBlocked || recovery !== null
  const syncDisabledReason = dirty ? t('group.modelEditor.sync.dirty') : undefined

  const aliasEditorLabels: ModelAliasEditorLabels = buildAliasEditorLabels(t, pendingPricingCount)
  const discoveryDrawerLabels: ModelDiscoveryDrawerLabels = {
    ...buildDiscoveryDrawerLabels(t),
    selectedDetail: (selected, available) =>
      t('group.modelEditor.drawer.selectedDetail', { selected, available }),
    legendLabel: t('group.modelEditor.drawer.legendLabel'),
    pricingLegend: t('group.modelEditor.drawer.pricingLegend'),
  }

  const { dialog: unsavedChangesDialog } = useUnsavedChanges({
    dirty,
    blocked: operationBlocked,
    allowRouteUpdate: (current, next) => {
      const sameGroup =
        current.routeId === next.routeId && String(current.params.id) === String(next.params.id)
      if (!sameGroup) return false
      const nextTab = typeof next.search.tab === 'string' ? next.search.tab : undefined
      const currentTab = typeof current.search.tab === 'string' ? current.search.tab : undefined
      if (unified) return nextTab !== 'credentials'
      return nextTab === 'models' && currentTab === 'models'
    },
  })

  // Latest-state refs so the effects below read current values without
  // re-subscribing on every draft keystroke (classic watches fire only on the
  // watched source, while guards read live state). Written in the first
  // passive effect of every commit — react-hooks/refs forbids render writes.
  const stateRef = useRef({
    dirty,
    operationBlocked,
    blocked,
    saved,
    draft,
    pending,
  })

  function hydrateModels(models: GroupModelsDto | undefined): void {
    const { dirty: isDirty, operationBlocked: isBlocked } = stateRef.current
    if (!models || isDirty || isBlocked) return
    const next = createModelDraft(models.items).map((item) => ({
      ...item,
      key: nextKeyRef.current++,
    }))
    setSaved(next)
    setDraft(next.map((item) => ({ ...item, sources: [...item.sources] })))
    setServerConflicts([])
    setSaveError('')
  }
  const hydrateModelsRef = useRef(hydrateModels)
  const runDiscoveryRef = useRef<() => Promise<void>>(async () => {})

  async function runDiscovery(): Promise<void> {
    if (!supportsModelDiscovery || stateRef.current.operationBlocked) return
    controllerRef.current?.abort()
    setDiscoveryReady(false)
    setDiscoveryBaseURLSuggestion(undefined)
    const active = new AbortController()
    controllerRef.current = active
    setPending('discover')
    try {
      const result = await discoverGroupModels(apiClient, groupId, active.signal)
      if (controllerRef.current !== active || stateRef.current.blocked) return
      setCandidates(result.models)
      setDiscoveryBaseURLSuggestion(result.base_url_suggestion)
      if (result.base_url_suggestion) return
      setDraft((current) => mergeCandidateMetadata(current, result.models))
      setDiscoveryReady(true)
    } catch (cause: unknown) {
      if (cause instanceof RequestCancelledError || controllerRef.current !== active) return
      setDiscoveryReady(false)
      setDiscoveryError(
        cause instanceof ApiError && cause.code === 'NO_ACTIVE_CREDENTIAL'
          ? t('group.modelEditor.noActiveCredential.title')
          : t('common.modelDiscoveryFailed'),
      )
    } finally {
      if (controllerRef.current === active) {
        controllerRef.current = undefined
        setPending(null)
      }
    }
  }

  // Sync pass — must run before every effect that reads the refs above.
  useEffect(() => {
    stateRef.current = { dirty, operationBlocked, blocked, saved, draft, pending }
    hydrateModelsRef.current = hydrateModels
    runDiscoveryRef.current = runDiscovery
  })

  useEffect(() => {
    hydrateModelsRef.current(query.data)
  }, [query.data])

  // Classic watch(props.blocked): unblocking re-runs hydration so edits that
  // arrived while blocked are picked up.
  const wasBlockedRef = useRef(blocked)
  useEffect(() => {
    if (wasBlockedRef.current && !blocked) hydrateModelsRef.current(query.data)
    wasBlockedRef.current = blocked
  }, [blocked, query.data])

  // Classic watch(dirty): a fresh edit clears the saved flash.
  useEffect(() => {
    if (dirty) clearSavedFeedback()
  }, [dirty, clearSavedFeedback])

  // Classic watch(props.groupId): switching groups drops discovery state.
  const lastGroupIdRef = useRef(groupId)
  useEffect(() => {
    if (lastGroupIdRef.current === groupId) return
    lastGroupIdRef.current = groupId
    setCandidates([])
    setDiscoveryReady(false)
    setDiscoveryBaseURLSuggestion(undefined)
    setSyncDialogOpen(false)
    setSyncError('')
  }, [groupId])

  // Classic watch([discoveryOpen, models, supported]): opening the drawer
  // triggers discovery once; closing aborts an in-flight discover.
  useEffect(() => {
    if (!routeState.discoveryOpen) {
      if (stateRef.current.pending === 'discover') controllerRef.current?.abort()
      return
    }
    if (
      supportsModelDiscovery &&
      query.data &&
      !stateRef.current.operationBlocked &&
      !discoveryReady
    ) {
      void runDiscoveryRef.current()
    }
  }, [routeState.discoveryOpen, query.data, supportsModelDiscovery, discoveryReady])

  const { setDiscoverySearch, setDiscoveryFilter, setDiscoveryOpen } = useGroupModelRoute(
    groupId,
    routeState,
    stateRef,
  )

  function updateModels(models: ModelDraftItem[]): void {
    if (stateRef.current.operationBlocked) return
    setServerConflicts([])
    setSaveError('')
    setDraft((current) => {
      const previousByKey = new Map(current.map((item) => [item.key, item] as const))
      return models.map((item) => {
        const previous = previousByKey.get(item.key)
        return {
          ...item,
          pricing_status:
            previous && previous.id === item.id ? item.pricing_status : pricingStatusForID(item.id),
          name: previous && previous.id === item.id ? item.name : item.id,
          sources: previous && previous.id === item.id ? [...item.sources] : [],
        }
      })
    })
  }

  function pricingStatusForID(id: string): ModelDraftItem['pricing_status'] {
    return knownPricingStatusByID.get(id.trim()) ?? 'pending'
  }

  function createManualRow(): ModelDraftItem {
    return {
      id: '',
      name: '',
      sources: [],
      alias: '',
      alias_enabled: false,
      weight: null,
      priority: null,
      pricing_status: 'pending',
      editable_id: true,
      key: nextKeyRef.current++,
    }
  }

  function addManual(): void {
    void modelEditorRef.current?.addManual()
  }

  function requestDiscovery(): void {
    if (!supportsModelDiscovery || stateRef.current.operationBlocked) return
    setCandidates([])
    setDiscoveryReady(false)
    setDiscoveryError('')
    if (drawerOpen) void runDiscovery()
    else setDiscoveryOpen(true)
  }

  function confirmCandidates(selectedCandidates: ModelCandidate[]): void {
    if (stateRef.current.operationBlocked) return
    setDraft((current) =>
      appendSelectedCandidates(current, selectedCandidates, (candidate) => ({
        id: candidate.id,
        editable_id: true,
        name: candidate.name,
        sources: [...candidate.sources],
        alias: '',
        alias_enabled: false,
        weight: null,
        priority: null,
        pricing_status: candidate.pricing_status,
        key: nextKeyRef.current++,
      })),
    )
    setServerConflicts([])
    setSaveError('')
    setDiscoveryOpen(false)
  }

  function setSyncModeValue(mode: ModelSyncMode): void {
    setSyncMode(mode)
    setSyncError('')
  }

  function setSyncDialogOpenValue(open: boolean): void {
    if (!open && pending === 'sync') return
    setSyncDialogOpen(open)
    if (!open) setSyncError('')
  }

  function requestSync(): void {
    if (syncDisabled) return
    setSyncMode('full')
    setSyncError('')
    setSyncDialogOpen(true)
  }

  async function acceptSavedModels(result: GroupModelsDto): Promise<void> {
    await cacheGroupModels(queryClient, groupId, result)
    const next = createModelDraft(result.items).map((item) => ({
      ...item,
      key: nextKeyRef.current++,
    }))
    setSaved(next)
    setDraft(next.map((item) => ({ ...item, sources: [...item.sources] })))
    setServerConflicts([])
    setRecovery(null)
  }

  async function refreshAfterUncertainWrite(): Promise<void> {
    setRecovery('checking')
    const result = await query.refetch()
    if (result.isError || !result.data) {
      setRecovery('failed')
      return
    }
    const previousByEntry = new Map(
      stateRef.current.saved.filter((item) => item.entry_id).map((item) => [item.entry_id, item]),
    )
    const refreshed = createModelDraft(result.data.items).map((item) => ({
      ...item,
      key: (item.entry_id && previousByEntry.get(item.entry_id)?.key) || nextKeyRef.current++,
    }))
    const reconciled = reconcileUncertainModels(
      stateRef.current.saved,
      stateRef.current.draft,
      refreshed,
      recoveryOperationRef.current,
    )
    setDraft(reconciled.draft)
    setSaved(reconciled.saved)
    setRecovery(reconciled.conflict || combinedRecoveryRef.current ? 'conflict' : 'ready')
    if (recoveryOperationRef.current === 'sync') {
      setDiscoveryReady(false)
      setSyncDialogOpen(false)
      setDiscoveryOpen(false)
    }
    void invalidateGroupModelDependents(queryClient, groupId)
  }

  async function confirmSync(): Promise<void> {
    if (stateRef.current.operationBlocked || syncChangeCount === 0 || syncConflicts.length) return
    const active = new AbortController()
    const models = syncRequestModels
    controllerRef.current = active
    setPending('sync')
    clearSavedFeedback()
    setSyncError('')
    try {
      const result = await replaceGroupModelsResource(apiClient, groupId, { models }, active.signal)
      if (controllerRef.current !== active || stateRef.current.blocked) return
      await acceptSavedModels(result)
      setDiscoveryReady(false)
      setSyncDialogOpen(false)
      setDiscoveryOpen(false)
      await invalidateGroupModelDependents(queryClient, groupId)
      showSavedFeedback()
    } catch (cause: unknown) {
      if (cause instanceof RequestCancelledError || controllerRef.current !== active) return
      setSyncError(t('group.modelEditor.sync.saveFailed'))
      combinedRecoveryRef.current = false
      recoveryOperationRef.current = 'sync'
      await refreshAfterUncertainWrite()
    } finally {
      if (controllerRef.current === active) {
        controllerRef.current = undefined
        setPending(null)
      }
    }
  }

  function requestSave(): void {
    if (
      stateRef.current.operationBlocked ||
      !canSave ||
      (recovery !== null && recovery !== 'ready')
    )
      return
    if (empty) {
      setEmptyConfirmOpen(true)
      return
    }
    void save()
  }

  async function save(): Promise<void> {
    if (
      stateRef.current.operationBlocked ||
      !canSave ||
      (recovery !== null && recovery !== 'ready')
    )
      return
    const active = new AbortController()
    controllerRef.current = active
    setPending('save')
    clearSavedFeedback()
    setSaveError('')
    let shouldFocusInvalid = false
    try {
      const result = await replaceGroupModelsResource(
        apiClient,
        groupId,
        { models: normalizedModels(draft, saved) },
        active.signal,
      )
      if (controllerRef.current !== active || stateRef.current.blocked) return
      await acceptSavedModels(result)
      setEmptyConfirmOpen(false)
      await invalidateGroupModelDependents(queryClient, groupId)
      showSavedFeedback()
    } catch (cause: unknown) {
      if (cause instanceof RequestCancelledError || controllerRef.current !== active) return
      combinedRecoveryRef.current = false
      recoveryOperationRef.current = 'save'
      await refreshAfterUncertainWrite()
      const nextConflicts =
        cause instanceof ApiError && cause.code === 'MODEL_NAME_CONFLICT'
          ? readModelNameConflicts(cause.data)
          : []
      if (nextConflicts.length) {
        setServerConflicts(nextConflicts)
        shouldFocusInvalid = true
      } else {
        setSaveError(t('group.modelEditor.saveFailed'))
      }
    } finally {
      if (controllerRef.current === active) {
        controllerRef.current = undefined
        setPending(null)
      }
    }
    if (shouldFocusInvalid) {
      await modelEditorRef.current?.focusFirstInvalid()
    }
  }

  function discard(): void {
    if (
      stateRef.current.operationBlocked ||
      (recovery !== null && recovery !== 'ready' && recovery !== 'conflict')
    )
      return
    clearSavedFeedback()
    setServerConflicts([])
    setSaveError('')
    setRecovery(null)
    setDraft(stateRef.current.saved.map((item) => ({ ...item, sources: [...item.sources] })))
  }

  async function focusFirstInvalid(): Promise<void> {
    await modelEditorRef.current?.focusFirstInvalid()
  }

  useImperativeHandle(ref, () => ({
    requestSave,
    discard,
    focusFirstInvalid,
    prepareCombined: () =>
      canSave && (recovery === null || recovery === 'ready') && !stateRef.current.operationBlocked
        ? normalizedModels(draft, saved)
        : undefined,
    acceptCombined: async (result) => {
      await acceptSavedModels(result)
      await invalidateGroupModelDependents(queryClient, groupId)
      showSavedFeedback()
    },
    recoverCombined: async () => {
      combinedRecoveryRef.current = true
      recoveryOperationRef.current = 'save'
      await refreshAfterUncertainWrite()
    },
    confirmCombinedEmpty: (action) => {
      emptyCombinedActionRef.current = action
      setEmptyConfirmOpen(true)
    },
  }))

  useGroupModelEditorReport(onStateChange, {
    dirty,
    pending: operationBlocked,
    error: saveBarError,
    saved: savedFeedback,
    invalid: recovery !== null && recovery !== 'ready',
    invalidRowCount,
  })

  useEffect(
    () => () => {
      controllerRef.current?.abort()
    },
    [],
  )

  return (
    <GroupModelsTabView
      {...{
        t,
        groupId,
        scheduleChannelId,
        unified,
        query,
        initialLoading,
        queryRefreshing,
        supportsModelDiscovery,
        discoveryDrawerLabels,
        routeState,
        candidates,
        discoveryError,
        discoveryBaseURLSuggestion,
        pending,
        operationBlocked,
        recovery,
        syncDialogOpen,
        syncMode,
        syncDiff,
        syncConflicts,
        syncError,
        syncDisabled,
        syncDisabledReason,
        emptyConfirmOpen,
        draft,
        conflicts,
        aliasEditorLabels,
        modelEditorRef,
        savedModelIDByKey,
        scheduleHrefFor,
        probeDialogs,
        unsavedChangesDialog,
        dirty,
        canSave,
        savePending,
        saveBarError,
        savedFeedback,
        invalidRowCount,
        currentModelIDs,
        probeProps: {
          nativeProbeProtocols,
          probeProtocolOptions,
          probeProtocol,
          setProbeProtocol,
          probePending,
          probeRowTarget,
          probeRow,
          supportsModelFingerprint,
          fingerprintRowTarget,
          fingerprintRunning,
          fingerprintRow,
        },
        onRequestDiscovery: requestDiscovery,
        onAddManual: addManual,
        onRefreshRecovery: () => void refreshAfterUncertainWrite(),
        onQueryRetry: () => void query.refetch(),
        onCreateManualRow: createManualRow,
        onUpdateModels: updateModels,
        onDiscoveryOpenChange: setDiscoveryOpen,
        onDiscoverySearchChange: setDiscoverySearch,
        onDiscoveryFilterChange: setDiscoveryFilter,
        onConfirmCandidates: confirmCandidates,
        onRequestSync: requestSync,
        onSyncDialogOpenChange: setSyncDialogOpenValue,
        onSyncModeChange: setSyncModeValue,
        onConfirmSync: confirmSync,
        onEmptyConfirmOpenChange: (open) => {
          setEmptyConfirmOpen(open)
          if (!open) emptyCombinedActionRef.current = null
        },
        onEmptyConfirmAction: () => {
          const combined = emptyCombinedActionRef.current
          emptyCombinedActionRef.current = null
          if (combined) {
            setEmptyConfirmOpen(false)
            combined()
          } else void save()
        },
        onDiscard: discard,
        onRequestSave: requestSave,
        onFocusFirstInvalid: () => void modelEditorRef.current?.focusFirstInvalid(),
      }}
    />
  )
}
