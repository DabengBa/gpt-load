import {
  AlertDialog,
  Button,
  EmptyState,
  Selector,
  Skeleton,
  Switch,
  Tooltip,
} from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { Plus, RefreshCw, Trash2, TriangleAlert } from 'lucide-react'
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react'

import { ApiError, RequestCancelledError } from '@shared/http/errors'
import { channelsQueryOptions } from '@shared/control/resources/channels'
import type { ModelFingerprintTargetDto } from '@shared/control/resources/fingerprint'
import {
  cacheGroupModels,
  discoverGroupModels,
  groupModelsQueryOptions,
  invalidateGroupModelDependents,
  invalidateGroupSettingsDependents,
  replaceGroupModelsResource,
  updateGroupSettings,
  type GroupModelsDto,
  type ModelDiscoveryBaseURLSuggestion,
} from '@shared/control/resources/groups'
import type { ModelCandidate } from '@shared/control/resources/providers'
import { enabledDataProtocols, type ProtocolValue } from '@shared/control/protocols'
import type { ModelProbeTargetDto } from '@shared/control/resources/model-probe'
import { reasoningEffortValues } from '@shared/control/resources/model-route-schedule'
import { isFingerprintDialogOpen } from '@shared/domain/models/fingerprint-run'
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
import {
  parseGroupModelsRouteQuery,
  serializeGroupModelsRouteQuery,
  type GroupModelsRouteState,
} from '@shared/routing/group-detail-route'
import { constrainCollectionSearch, type SharedRouteQuery } from '@shared/routing/route-query'
import { pagePath } from '@shared/routing/page-routes'

import { useStableLoading } from '../../../app/collection-loading'
import { useT } from '../../../app/i18n'
import { RouteLink } from '../../../app/route-link'
import { stringifySharedRouteSearch } from '../../../app/search-codec'
import { useAppServices } from '../../../app/services'
import { useTransientFlag } from '../../../app/use-transient-flag'
import { useUnsavedChanges } from '../../../app/use-unsaved-changes'

import { StickySaveBar } from '../../../components/StickySaveBar'
import { ModelDiscoveryDrawer } from '../../models/ModelDiscoveryDrawer'
import { InlineNotice } from '../../../components/InlineNotice'
import { ModelFingerprintDialog } from '../../models/ModelFingerprintDialog'
import { ModelProbeDialog } from '../../models/ModelProbeDialog'
import { useModelFingerprint } from '../../models/use-model-fingerprint'
import { useModelProbe } from '../../models/use-model-probe'
import type { GroupEditorState, GroupModelsEditorHandle } from '../editor-handles'
import {
  ModelAliasEditor,
  type ModelAliasEditorHandle,
} from '@app/features/models/ModelAliasEditor'
import { GroupModelSyncDialog } from './GroupModelSyncDialog'
import { analyzeModelDraft } from './model-editor-analysis'
import { buildAliasEditorLabels } from './model-editor-labels'
import './group-model-rows.css'

const nativeDataProbeProtocols = new Set<ProtocolValue>([
  'openai-embeddings',
  'gemini-embeddings',
  'rerank',
])

// The backend derives the fingerprint challenge route from the channel's probe
// contract, and a challenge needs generated text. A channel therefore declares
// fingerprint support exactly when its declared probe route is one of the
// generative probe protocols.
const fingerprintProbeProtocols = new Set<ProtocolValue>([
  'openai-completions',
  'openai-responses',
  'anthropic',
  'gemini',
])

function groupDetailHref(groupId: number): string {
  return `${pagePath('groups')}/${groupId}`
}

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
  const { apiClient, toast } = useAppServices()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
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

  const probe = useModelProbe()
  const fingerprint = useModelFingerprint()

  // Only a channel whose probe route is a generative protocol declares a
  // fingerprint challenge route; the button itself never probes upstream.
  const supportsModelFingerprint =
    channelsQuery.data?.items
      .find(({ channel_id }) => channel_id === channelId)
      ?.routes.some(
        (route) =>
          route.operation === 'probe' && fingerprintProbeProtocols.has(route.client_protocol),
      ) ?? false

  // In-flight guard for the probe's "apply enabled" action. Drives the dialog's
  // controlled `applying` prop and must be reset before returning on every path.
  const [probeApplying, setProbeApplying] = useState(false)
  // The enabled state for the only group this tab controls. `enabled` is the
  // single source of truth for the enabled initial value (default true).
  const groupEnabledById = new Map<number, boolean>([[groupId, enabled]])
  const [probeProtocol, setProbeProtocol] = useState<ProtocolValue | ''>('')
  const nativeProbeProtocols = new Set(
    (channelsQuery.data?.items.find(({ channel_id }) => channel_id === channelId)?.routes ?? [])
      .filter((route) => route.operation === 'probe' && route.route_mode === 'native')
      .map((route) => route.client_protocol)
      .filter(
        (value): value is ProtocolValue =>
          enabledDataProtocols.includes(value) && nativeDataProbeProtocols.has(value),
      ),
  )
  const probeProtocolOptions = [
    { value: '', label: t('monitor.modelProbe.defaultProtocol') },
    ...[...nativeProbeProtocols].map((value) => ({
      value,
      label: t(
        value === 'gemini-embeddings'
          ? 'monitor.modelProbe.protocols.geminiEmbeddings'
          : value === 'openai-embeddings'
            ? 'monitor.modelProbe.protocols.openaiEmbeddings'
            : 'monitor.modelProbe.protocols.rerank',
      ),
    })),
  ]

  // Only a saved, unrenamed row identifies a model that is compiled into the route
  // targets; probing a draft would return a meaningless target_unavailable.
  function probeRowTarget(item: ModelDraftItem): ModelProbeTargetDto | null {
    const id = item.id.trim()
    if (id === '' || savedModelIDByKey.get(item.key) !== id) return null
    return {
      group_id: groupId,
      model: id,
      ...(probeProtocol ? { protocol: probeProtocol } : {}),
    }
  }

  // Fingerprint detection has no protocol override: the backend executes the
  // challenges through the target's own route, and only a saved row identifies
  // a compiled route target.
  function fingerprintRowTarget(item: ModelDraftItem): ModelFingerprintTargetDto | null {
    const id = item.id.trim()
    if (id === '' || savedModelIDByKey.get(item.key) !== id) return null
    return { group_id: groupId, model: id }
  }

  const [pendingProbe, setPendingProbe] = useState<ModelProbeTargetDto | null>(null)

  // A disabled group still serves a probe on explicit request, but it asks first so
  // the upstream call is never a surprise.
  function probeRow(item: ModelDraftItem): void {
    const target = probeRowTarget(item)
    if (target === null) return
    if (enabled) {
      void probe.start([target])
      return
    }
    setPendingProbe(target)
  }

  function confirmProbe(): void {
    const target = pendingProbe
    setPendingProbe(null)
    if (target !== null) void probe.start([target], { disabledGroupIds: [target.group_id] })
  }

  function viewProbeLog(logId: string): void {
    void navigate({
      to: pagePath('logs'),
      search: { selected_request_id: logId },
    })
  }

  function fingerprintRow(item: ModelDraftItem): void {
    const target = fingerprintRowTarget(item)
    if (target === null) return
    void fingerprint.start(target)
  }

  function retryFingerprint(): void {
    const target = fingerprint.run.target
    if (target !== null) void fingerprint.start(target)
  }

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

  // Persist the probe's proposed enabled changes per group and invalidate the
  // affected group representations. Keeps the dialog open on failure so the user
  // can retry; never reports success unless every write settled.
  async function onApplyProbeEnabled(changes: Map<number, boolean>): Promise<void> {
    setProbeApplying(true)
    const results = await Promise.allSettled(
      [...changes.entries()].map(async ([targetGroupId, next]) => {
        await updateGroupSettings(apiClient, targetGroupId, { enabled: next })
        await invalidateGroupSettingsDependents(queryClient, targetGroupId)
      }),
    )
    const ok = results.every((result) => result.status === 'fulfilled')
    setProbeApplying(false)
    if (ok) {
      toast.show({
        message: t('monitor.modelProbe.toggle.applied', { count: changes.size }),
        tone: 'success',
      })
      probe.close()
    } else {
      toast.show({ message: t('monitor.modelProbe.toggle.applyFailed'), tone: 'danger' })
    }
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
    title: t('group.modelEditor.drawer.title'),
    description: t('group.modelEditor.drawer.description'),
    close: t('group.modelEditor.drawer.close'),
    loading: t('group.modelEditor.drawer.loading'),
    search: t('group.modelEditor.drawer.search'),
    clearSearch: t('group.modelEditor.clearSearch'),
    filterLabel: t('group.modelEditor.drawer.filterLabel'),
    filterUnadded: t('group.modelEditor.drawer.filterAvailable'),
    filterAll: t('group.modelEditor.drawer.filterAll'),
    alreadyAdded: t('group.modelEditor.drawer.alreadyAdded'),
    unadded: t('group.modelEditor.drawer.filterAvailable'),
    noMatches: t('group.modelEditor.drawer.noMatches'),
    empty: t('group.modelEditor.drawer.empty'),
    selected: (count) => t('group.modelEditor.drawer.selected', { count }),
    selectedDetail: (selected, available) =>
      t('group.modelEditor.drawer.selectedDetail', { selected, available }),
    legendLabel: t('group.modelEditor.drawer.legendLabel'),
    pricingLegend: t('group.modelEditor.drawer.pricingLegend'),
    selectAll: t('group.modelEditor.drawer.selectAll'),
    deselectAll: t('group.modelEditor.drawer.deselectAll'),
    retry: t('common.retry'),
    cancel: t('common.cancel'),
    confirm: t('group.modelEditor.drawer.confirm'),
    pricingStatus: {
      pending: t('group.modelEditor.pricingStatus.pending'),
      configured: t('group.modelEditor.pricingStatus.configured'),
    },
    pricingDiscovered: (source) => t('group.modelEditor.pricingStatus.discovered', { source }),
    sources: {
      catalog: t('group.modelEditor.sources.catalog'),
      live: t('group.modelEditor.sources.live'),
    },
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
  const onStateChangeRef = useRef(onStateChange)

  // Sync pass — must run before every effect that reads the refs above.
  useEffect(() => {
    stateRef.current = { dirty, operationBlocked, blocked, saved, draft, pending }
    hydrateModelsRef.current = hydrateModels
    runDiscoveryRef.current = runDiscovery
    onStateChangeRef.current = onStateChange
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

  function navigateRoute(state: GroupModelsRouteState, replace = false): void {
    void navigate({
      to: groupDetailHref(groupId),
      search: serializeGroupModelsRouteQuery(state),
      replace,
    })
  }

  function updateRoute(patch: Partial<GroupModelsRouteState>, replace = false): void {
    navigateRoute({ ...routeState, ...patch }, replace)
  }

  function setDiscoverySearch(value: string): void {
    if (stateRef.current.operationBlocked) return
    updateRoute({ discoverySearch: constrainCollectionSearch(value) }, true)
  }

  function setDiscoveryFilter(value: 'unadded' | 'all'): void {
    if (stateRef.current.operationBlocked) return
    updateRoute({ discoveryFilter: value })
  }

  function setDiscoveryOpen(open: boolean): void {
    if (stateRef.current.operationBlocked) return
    updateRoute(
      open
        ? { discoveryOpen: true }
        : {
            discoveryOpen: false,
            discoverySearch: undefined,
            discoveryFilter: 'unadded',
          },
    )
  }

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

  // Classic watch([dirty, operationBlocked, saveBarError, savedFeedback]):
  // report aggregate state to the host's unified save bar.
  useEffect(() => {
    onStateChangeRef.current({
      dirty,
      pending: operationBlocked,
      error: saveBarError,
      saved: savedFeedback,
      invalid: recovery !== null && recovery !== 'ready',
      invalidRowCount,
    })
  }, [dirty, operationBlocked, saveBarError, savedFeedback, invalidRowCount, recovery])

  useEffect(
    () => () => {
      controllerRef.current?.abort()
    },
    [],
  )

  return (
    <section {...stylex.props(styles.root)} aria-labelledby="group-models-heading">
      <header {...stylex.props(styles.header)}>
        <h2 id="group-models-heading" {...stylex.props(styles.heading)}>
          {t('group.modelEditor.title')}
        </h2>
        <div {...stylex.props(styles.headerActions)}>
          {supportsModelDiscovery && (
            <Button
              variant="secondary"
              size="sm"
              isLoading={pending === 'discover'}
              isDisabled={!query.data || operationBlocked}
              onClick={requestDiscovery}
              icon={<RefreshCw size={16} aria-hidden />}
              label={t('group.modelEditor.discover')}
            />
          )}
          <Button
            size="sm"
            isDisabled={!query.data || operationBlocked}
            onClick={addManual}
            icon={<Plus size={16} aria-hidden />}
            label={t('group.modelEditor.add')}
          />
        </div>
      </header>

      {recovery !== null && (
        <div role="alert">
          {t(
            recovery === 'failed'
              ? 'group.modelEditor.recoveryFailed'
              : recovery === 'conflict'
                ? 'group.modelEditor.recoveryConflict'
                : recovery === 'checking'
                  ? 'group.modelEditor.recoveryChecking'
                  : 'group.modelEditor.recoveryReady',
          )}
          {recovery === 'failed' && (
            <Button
              size="sm"
              label={t('common.retry')}
              onClick={() => void refreshAfterUncertainWrite()}
            />
          )}
          {(recovery === 'ready' || recovery === 'conflict') && (
            <Button size="sm" label={t('group.modelEditor.reviewServer')} onClick={discard} />
          )}
        </div>
      )}

      {queryRefreshing && (
        <div
          role="status"
          aria-label={t('group.modelEditor.loading')}
          {...stylex.props(styles.refreshing)}
        >
          <RefreshCw size={13} aria-hidden />
        </div>
      )}

      {(query.isPending && !query.data) || initialLoading ? (
        <div
          role="status"
          aria-label={t('group.modelEditor.loading')}
          {...stylex.props(styles.skeleton)}
        >
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
        </div>
      ) : query.isError && !query.data ? (
        <div role="alert">
          <EmptyState
            title={t('group.modelEditor.loadFailed')}
            icon={<TriangleAlert size={20} />}
            actions={
              <Button
                variant="secondary"
                size="sm"
                label={t('common.retry')}
                onClick={() => void query.refetch()}
              />
            }
          />
        </div>
      ) : query.data ? (
        <>
          <div className="group-model-rows">
            <ModelAliasEditor
              ref={modelEditorRef}
              value={draft}
              conflicts={conflicts}
              labels={aliasEditorLabels}
              createRow={createManualRow}
              disabled={operationBlocked}
              searchable={false}
              addable={false}
              hideEmptyHeader
              hideActionsHeader
              thirdColumnLabel={t('group.modelEditor.schedulingPricing')}
              onChange={updateModels}
              removeColumnLabel={t('group.modelEditor.removeColumn')}
              removeIcon={<Trash2 size={16} aria-hidden="true" />}
              extraColumn={{
                label: t('group.modelEditor.testAlias'),
                render: (item) => (
                  <div {...stylex.props(styles.testAlias)} data-testid="group-models__test-alias">
                    {item.test_alias ? (
                      <code {...stylex.props(styles.testAliasCode)}>{item.test_alias}</code>
                    ) : (
                      <span className="group-model-test-alias-pending">
                        {t('group.modelEditor.testAliasPending')}
                      </span>
                    )}
                  </div>
                ),
              }}
              splitRoutingColumns
              renderReasoningColumn={(item) => (
                <div {...stylex.props(styles.pricingCell)}>
                  <label {...stylex.props(styles.scheduleControl)}>
                    <select
                      aria-label={t('group.modelEditor.reasoningFor', {
                        id: item.alias.trim() ? `${item.id} (${item.alias})` : item.id,
                      })}
                      value={item.reasoning_effort ?? ''}
                      disabled={operationBlocked}
                      {...stylex.props(styles.scheduleSelect)}
                      onChange={(event) =>
                        updateModels(
                          draft.map((row) =>
                            row.key === item.key
                              ? { ...row, reasoning_effort: event.target.value }
                              : row,
                          ),
                        )
                      }
                    >
                      <option value="">{t('group.modelEditor.reasoningInherit')}</option>
                      {reasoningEffortValues
                        .filter(
                          (value) =>
                            value !== 'none' ||
                            (scheduleChannelId !== 'gemini' &&
                              scheduleChannelId !== 'google_vertex') ||
                            item.reasoning_effort === 'none',
                        )
                        .map((value) => (
                          <option
                            key={value}
                            value={value}
                            disabled={
                              value === 'none' &&
                              (scheduleChannelId === 'gemini' ||
                                scheduleChannelId === 'google_vertex')
                            }
                          >
                            {value}
                          </option>
                        ))}
                    </select>
                  </label>
                  <div {...stylex.props(styles.scheduleControl)}>
                    <Switch
                      id={`group-model-enabled-${groupId}-${item.key}`}
                      size="sm"
                      isLabelHidden
                      value={item.enabled ?? true}
                      isDisabled={operationBlocked}
                      label={t('group.modelEditor.enabledFor', {
                        id: item.alias.trim() ? `${item.id} (${item.alias})` : item.id,
                      })}
                      onChange={(checked) =>
                        updateModels(
                          draft.map((row) =>
                            row.key === item.key ? { ...row, enabled: checked } : row,
                          ),
                        )
                      }
                    />
                  </div>
                </div>
              )}
              renderThirdColumn={(item) => (
                <div {...stylex.props(styles.pricingCell)}>
                  {item.pricing_status === 'pending' &&
                  item.price_id !== undefined &&
                  savedModelIDByKey.get(item.key) === item.id.trim() ? (
                    <RouteLink
                      to={`${pagePath('schedule')}${stringifySharedRouteSearch({ selected_price_id: item.price_id })}`}
                      {...stylex.props(styles.pricingLink)}
                    >
                      <span className="group-model-price-status group-model-price-status--pending">
                        {t('group.modelEditor.pricingStatus.pending')}
                      </span>
                    </RouteLink>
                  ) : (
                    <span
                      className={`group-model-price-status group-model-price-status--${item.pricing_status}`}
                    >
                      {t(`group.modelEditor.pricingStatus.${item.pricing_status}`)}
                    </span>
                  )}
                  {item.circuit_breaker && (
                    <span {...stylex.props(styles.breakerSummary)}>
                      {t('group.modelEditor.breaker')}:{' '}
                      {item.circuit_breaker.blacklist_threshold ?? '—'}
                    </span>
                  )}
                </div>
              )}
              renderRowActions={(item) => (
                <div {...stylex.props(styles.pricingCell)}>
                  <RouteLink
                    to={scheduleHrefFor(item)}
                    {...stylex.props(styles.scheduleLink)}
                    data-testid="group-models__schedule-link"
                  >
                    {t('group.modelEditor.schedule')}
                  </RouteLink>
                  {nativeProbeProtocols.size > 0 && (
                    <Selector
                      size="sm"
                      variant="input"
                      label={t('monitor.modelProbe.protocolLabel')}
                      options={probeProtocolOptions}
                      value={probeProtocol}
                      onChange={(value) => setProbeProtocol(value as ProtocolValue | '')}
                      isDisabled={probe.pending}
                    />
                  )}
                  <span className="group-model-row-action">
                    <Tooltip
                      content={
                        probeRowTarget(item) === null ? t('monitor.modelProbe.draftHint') : ''
                      }
                    >
                      <Button
                        variant="ghost"
                        size="sm"
                        isDisabled={probeRowTarget(item) === null || probe.pending}
                        onClick={() => probeRow(item)}
                        label={t('monitor.modelProbe.button')}
                      />
                    </Tooltip>
                  </span>
                  {supportsModelFingerprint && (
                    <span className="group-model-row-action">
                      <Tooltip
                        content={
                          fingerprintRowTarget(item) === null
                            ? t('monitor.modelFingerprint.draftHint')
                            : ''
                        }
                      >
                        <Button
                          variant="ghost"
                          size="sm"
                          isDisabled={
                            fingerprintRowTarget(item) === null ||
                            fingerprint.run.status === 'running'
                          }
                          onClick={() => fingerprintRow(item)}
                          label={t('monitor.modelFingerprint.button')}
                        />
                      </Tooltip>
                    </span>
                  )}
                </div>
              )}
            />
          </div>
          {!probe.open && probe.targets.length > 0 && (
            <Button
              variant="secondary"
              size="sm"
              label={t('monitor.modelProbe.viewLast')}
              onClick={probe.reopen}
            />
          )}
          <ModelProbeDialog
            open={probe.open}
            pending={probe.pending}
            failed={probe.failed}
            stopped={probe.stopped}
            results={probe.results}
            groupEnabledById={groupEnabledById}
            applying={probeApplying}
            disabledGroupIds={enabled ? [] : [groupId]}
            total={probe.total}
            completed={probe.completed}
            onOpenChange={(open) => {
              if (!open) probe.close()
            }}
            onStop={probe.stop}
            onRetry={() =>
              void probe.start(probe.targets, { disabledGroupIds: enabled ? [] : [groupId] })
            }
            onViewLog={viewProbeLog}
            onApplyEnabled={onApplyProbeEnabled}
          />
          <ModelFingerprintDialog
            open={isFingerprintDialogOpen(fingerprint.run)}
            pending={fingerprint.run.status === 'running' || fingerprint.run.status === 'retrying'}
            failure={fingerprint.run.status === 'failed' ? fingerprint.run.failure : null}
            retryFailure={
              fingerprint.run.status === 'retry_failed' ? fingerprint.run.failure : null
            }
            result={fingerprint.run.result}
            onOpenChange={(open) => {
              if (!open) fingerprint.close()
            }}
            onRetry={retryFingerprint}
            onRetryChallenge={(challengeId) => {
              const result = fingerprint.run.result
              if (result?.run_id == null) return
              void fingerprint.retryChallenge({
                group_id: result.group_id,
                model: result.model,
                run_id: result.run_id,
                challenge_id: challengeId,
              })
            }}
            onViewLog={viewProbeLog}
          />
          <AlertDialog
            isOpen={pendingProbe !== null}
            onOpenChange={(open) => {
              if (!open) setPendingProbe(null)
            }}
            title={t('monitor.modelProbe.disabledConfirm.title')}
            description={t('monitor.modelProbe.disabledConfirm.description')}
            cancelLabel={t('monitor.modelProbe.disabledConfirm.cancel')}
            actionLabel={t('monitor.modelProbe.disabledConfirm.confirm')}
            onAction={confirmProbe}
          />
          {supportsModelDiscovery && (
            <ModelDiscoveryDrawer
              open={drawerOpen}
              candidates={candidates}
              currentIds={currentModelIDs}
              loading={pending === 'discover'}
              error={discoveryError}
              diagnostic={
                discoveryBaseURLSuggestion && (
                  <InlineNotice tone="warning">
                    {t('import.connection.baseURLSuggestionSettings', {
                      url: discoveryBaseURLSuggestion.base_url,
                      status: String(discoveryBaseURLSuggestion.status_code),
                    })}
                  </InlineNotice>
                )
              }
              labels={discoveryDrawerLabels}
              dismissible={!operationBlocked}
              blocked={operationBlocked}
              search={routeState.discoverySearch ?? ''}
              filter={routeState.discoveryFilter}
              onOpenChange={setDiscoveryOpen}
              onSearchChange={setDiscoverySearch}
              onFilterChange={setDiscoveryFilter}
              onRetry={requestDiscovery}
              onConfirm={confirmCandidates}
              footerActions={
                <Tooltip content={syncDisabledReason ?? ''}>
                  <Button
                    variant="secondary"
                    size="sm"
                    isDisabled={syncDisabled}
                    onClick={requestSync}
                    label={t('group.modelEditor.sync.action')}
                  />
                </Tooltip>
              }
            />
          )}

          <GroupModelSyncDialog
            open={syncDialogOpen}
            mode={syncMode}
            additions={syncDiff.additions}
            removals={syncDiff.removals}
            conflicts={syncConflicts}
            pending={pending === 'sync'}
            error={syncError}
            onOpenChange={setSyncDialogOpenValue}
            onModeChange={setSyncModeValue}
            onConfirm={confirmSync}
          />

          <AlertDialog
            isOpen={emptyConfirmOpen}
            onOpenChange={(open) => {
              setEmptyConfirmOpen(open)
              if (!open) emptyCombinedActionRef.current = null
            }}
            title={t('group.modelEditor.emptyConfirm.title')}
            description={t('group.modelEditor.emptyConfirm.description')}
            cancelLabel={t('group.modelEditor.emptyConfirm.cancel')}
            actionLabel={t('group.modelEditor.emptyConfirm.confirm')}
            actionVariant="destructive"
            isActionLoading={pending === 'save'}
            onAction={() => {
              const combined = emptyCombinedActionRef.current
              emptyCombinedActionRef.current = null
              if (combined) {
                setEmptyConfirmOpen(false)
                combined()
              } else void save()
            }}
          />

          {!unified && (
            <StickySaveBar
              appearance="ledger"
              errorPlacement="floating"
              alwaysVisible
              dirty={dirty}
              pending={savePending}
              status={saveBarError ? 'error' : savedFeedback ? 'saved' : 'idle'}
              error={saveBarError}
              errorActionLabel={invalidRowCount ? t('group.modelEditor.locateFirstInvalid') : ''}
              onErrorAction={() => void modelEditorRef.current?.focusFirstInvalid()}
              statusContent={
                <div>
                  <strong>
                    {savePending
                      ? t('group.modelEditor.saving')
                      : savedFeedback
                        ? t('group.modelEditor.savedFeedback')
                        : dirty
                          ? t('group.modelEditor.unsaved')
                          : t('group.modelEditor.saved')}
                  </strong>
                  <span>
                    {savePending
                      ? t('group.modelEditor.savingNote')
                      : savedFeedback
                        ? t('group.modelEditor.savedFeedbackNote')
                        : dirty
                          ? invalidRowCount > 0
                            ? t('group.modelEditor.invalidNote', { count: invalidRowCount })
                            : t('group.modelEditor.dirtyNote')
                          : t('group.modelEditor.saveNote')}
                  </span>
                </div>
              }
              actions={
                <>
                  <Button
                    variant="ghost"
                    size="sm"
                    isDisabled={savePending || !dirty}
                    onClick={discard}
                    label={t('common.discard')}
                  />
                  <Button
                    size="sm"
                    isDisabled={
                      savePending || !canSave || (recovery !== null && recovery !== 'ready')
                    }
                    onClick={requestSave}
                    label={t('group.modelEditor.save')}
                  />
                </>
              }
            />
          )}
        </>
      ) : null}
      {unsavedChangesDialog}
    </section>
  )
}

const styles = stylex.create({
  root: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    gap: 0,
    minWidth: 0,
    paddingTop: 0,
  },
  header: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
    marginBottom: 'var(--detail-panel-header-spacing)',
    borderBottomWidth: '1px',
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBottom: 'var(--space-4)',
  },
  heading: {
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
  },
  headerActions: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    minWidth: 0,
  },
  refreshing: {
    display: 'flex',
    justifyContent: 'flex-end',
    color: 'var(--color-text-faint)',
    paddingBottom: 'var(--space-2)',
  },
  skeleton: {
    display: 'grid',
    gap: '2px',
  },
  pricingCell: {
    display: 'flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: '4px 8px',
  },
  scheduleControl: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '4px',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
  },
  scheduleSelect: {
    minHeight: 'var(--control-sm)',
    maxWidth: '100%',
    color: 'var(--color-text)',
    backgroundColor: 'var(--color-surface)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
  },
  testAlias: {
    display: 'inline-flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: '4px',
  },

  testAliasCode: {
    minWidth: 0,
    overflowWrap: 'anywhere',
    fontSize: 'var(--text-meta)',
  },
  pricingLink: {
    textDecoration: 'none',
    color: 'inherit',
  },
  scheduleLink: {
    color: 'var(--color-action)',
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
  },
  breakerSummary: {
    color: 'var(--color-text-muted)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-meta)',
    fontVariantNumeric: 'tabular-nums',
  },
})
