import { validHeaderRules } from '../../../components/header-rule-rows'
import { collectErrors, createRows, rulesValid } from './parameter-override-rules'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type ComponentProps,
  type Dispatch,
  type ReactNode,
  type Ref,
  type SetStateAction,
} from 'react'
import { createPortal } from 'react-dom'

import type { AccessProtocol, GroupSettingsDto } from '@shared/control/types'
import type { ChannelFieldDto } from '@shared/control/resources/channels'
import { channelsQueryOptions } from '@shared/control/resources/channels'

import {
  cacheGroupSettings,
  cacheRecoveredGroupSettings,
  getGroupSettings,
  groupModelsQueryOptions,
  groupSettingsQueryOptions,
  invalidateGroupSettingsDependents,
  updateGroupSettings,
} from '@shared/control/resources/groups'
import { ApiError, RequestCancelledError } from '@shared/http/errors'

import { useStableLoading } from '../../../app/collection-loading'
import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { usePortalTarget } from '../../../app/use-portal-target'
import { useTransientFlag } from '../../../app/use-transient-flag'
import { useUnsavedChanges } from '../../../app/use-unsaved-changes'
import type { GroupSettingsEditorHandle, GroupEditorState } from '../editor-handles'
import { GroupSettingsAdvanced } from './GroupSettingsAdvanced'
import { useGroupOverrideFlags, useGroupProxyDraft } from './use-group-settings-overrides'
import {
  useGroupSettingsFieldsMutators,
  useGroupSettingsOverrideMutators,
} from './use-group-settings-mutators'
import {
  buildGroupSettingsPatch,
  createGroupSettingsDraft,
  type GroupSettingsDraft,
} from '@shared/domain/groups/settings/group-settings-patch'

import { GroupSettingsView } from './GroupSettingsView'
import { useGroupConnectionTest } from './use-group-connection-test'
import { validateGroupSettingsDraft } from './group-settings-validation'
import { useGroupSettingsEditorReport } from './use-group-settings-editor-report'

interface SettingsSaveContext {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  t: ReturnType<typeof useT>
  groupId: number
  active: AbortController
  patch: ReturnType<typeof buildGroupSettingsPatch>
  proxyValue: ReturnType<typeof useGroupProxyDraft>['proxyState']['value']
  isCurrent: () => boolean
  clearController: () => void
  setPending: (pending: boolean) => void
  clearSavedFeedback: () => void
  setError: (message: string) => void
  clearConfirmation: () => void
  requireConfirmation: () => void
  resetSavedDraft: (result: GroupSettingsDto) => void
  cacheResult: (result: GroupSettingsDto) => void
  invalidateDependents: () => Promise<unknown>
  showSavedFeedback: () => void
}

async function saveGroupSettings(ctx: SettingsSaveContext): Promise<void> {
  const { apiClient, t, groupId, active, patch, proxyValue } = ctx
  ctx.setPending(true)
  ctx.clearSavedFeedback()
  ctx.setError('')
  try {
    const body = {
      ...patch,
      ...(proxyValue !== undefined ? { proxy: proxyValue } : {}),
    }
    const result = await updateGroupSettings(apiClient, groupId, body, active.signal)
    if (!ctx.isCurrent()) return
    ctx.clearConfirmation()
    ctx.resetSavedDraft(result)
    ctx.cacheResult(result)
    await ctx.invalidateDependents()
    ctx.showSavedFeedback()
  } catch (cause: unknown) {
    if (cause instanceof RequestCancelledError || !ctx.isCurrent()) return
    if (cause instanceof ApiError && cause.code === 'SITE_ROOT_CHANGE_CONFIRMATION_REQUIRED') {
      ctx.requireConfirmation()
      ctx.setError(t('siteAccess.confirmError'))
    } else ctx.setError(t('group.settings.saveFailed'))
  } finally {
    if (ctx.isCurrent()) {
      ctx.clearController()
      ctx.setPending(false)
    }
  }
}

interface EnabledToggleContext {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  queryClient: ReturnType<typeof useQueryClient>
  t: ReturnType<typeof useT>
  groupId: number
  next: boolean
  saveEnabled: (result: GroupSettingsDto) => void
  clearDraftEnabled: () => void
  setEnabledPending: (pending: boolean) => void
  setError: (message: string) => void
}

async function toggleGroupEnabled(ctx: EnabledToggleContext): Promise<void> {
  const { apiClient, queryClient, t, groupId, next, clearDraftEnabled } = ctx
  ctx.setEnabledPending(true)
  ctx.setError('')
  try {
    const result = await updateGroupSettings(apiClient, groupId, { enabled: next })
    ctx.saveEnabled(result)
    clearDraftEnabled()
    cacheGroupSettings(queryClient, groupId, result)
    await invalidateGroupSettingsDependents(queryClient, groupId)
  } catch {
    ctx.setError(t('group.settings.saveFailed'))
  } finally {
    ctx.setEnabledPending(false)
  }
}

const parameterOverrideOperations = new Set([
  'chat_completion',
  'responses_create',
  'images_generate',
  'embeddings_create',
  'rerank',
])

/**
 * Classic features/groups/settings/GroupSettingsTab.vue — group settings draft
 * editor with runtime overrides, header rules, parameter overrides, and the
 * unified-mode advanced portal into #group-settings-advanced-target.
 */
function makeAllowRouteUpdate(unified: boolean) {
  return (
    current: { routeId: string; params: Record<string, unknown>; search: Record<string, unknown> },
    next: { routeId: string; params: Record<string, unknown>; search: Record<string, unknown> },
  ) => {
    const sameGroup =
      current.routeId === next.routeId && String(current.params.id) === String(next.params.id)
    if (!sameGroup) return false
    const nextTab = typeof next.search.tab === 'string' ? next.search.tab : undefined
    const currentTab = typeof current.search.tab === 'string' ? current.search.tab : undefined
    if (unified) return nextTab !== 'credentials'
    return nextTab === 'settings' && currentTab === 'settings'
  }
}

type AdvancedPanelProps = Parameters<typeof GroupSettingsAdvanced>[0] & {
  portalTarget: HTMLElement | null
  portal: boolean
}

function AdvancedPanel({ portalTarget, portal, ...advancedProps }: AdvancedPanelProps) {
  const advanced = <GroupSettingsAdvanced {...advancedProps} />
  return <>{portal && portalTarget ? createPortal(advanced, portalTarget) : advanced}</>
}

function selectParameterOverrideProtocols(
  selectedChannel:
    { routes: readonly { operation: string; client_protocol: AccessProtocol }[] } | undefined,
): AccessProtocol[] {
  return [
    ...new Set(
      (selectedChannel?.routes ?? [])
        .filter(({ operation }) => parameterOverrideOperations.has(operation))
        .map(({ client_protocol }) => client_protocol),
    ),
  ]
}

type DraftValidityInput = {
  providerUrlInvalid: boolean
  siteAccessInvalid: boolean
  rootConfirmationRequired: boolean
  nameError: string
  paramErrors: Record<string, string>
  timeoutValid: boolean
  policyCountsValid: boolean
  headerRulesValid: boolean
  parameterOverridesValid: boolean
  proxyInvalid: boolean
}

// Until the first edit, validate the loaded rules without publishing a draft.
function editorValidity(
  draft: GroupSettingsDraft | undefined,
  headers: ReturnType<typeof useGroupOverrideFlags>['displayedHeaderRules'],
  headerRulesValid: boolean,
  parameterOverridesValid: boolean | undefined,
  t: ReturnType<typeof useT>,
) {
  return {
    headerRulesValid: headerRulesValid && validHeaderRules(headers, 'request'),
    parameterOverridesValid:
      parameterOverridesValid ??
      rulesValid(collectErrors(createRows(draft?.overrides.parameter_overrides ?? []), t)),
  }
}

function isDraftValid(v: DraftValidityInput): boolean {
  return (
    !v.providerUrlInvalid &&
    !v.siteAccessInvalid &&
    !v.rootConfirmationRequired &&
    !v.nameError &&
    Object.keys(v.paramErrors).length === 0 &&
    v.timeoutValid &&
    v.policyCountsValid &&
    v.headerRulesValid &&
    v.parameterOverridesValid &&
    !v.proxyInvalid
  )
}

function isDraftDirty(input: {
  deleted: boolean
  patch: object
  headerRulesInvalidEdits: boolean
  parameterOverridesInvalidEdits: boolean
  proxyDirty: boolean
}): boolean {
  return (
    !input.deleted &&
    (Object.keys(input.patch).length > 0 ||
      input.headerRulesInvalidEdits ||
      input.parameterOverridesInvalidEdits ||
      input.proxyDirty)
  )
}

type GroupSettingsEditorSyncInput = {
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

function useGroupSettingsEditorSync({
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

type GroupSettingsEditorActionsInput = {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  queryClient: ReturnType<typeof useQueryClient>
  t: ReturnType<typeof useT>
  groupId: number
  onStateChange: (state: GroupEditorState) => void
  ref?: Ref<GroupSettingsEditorHandle>
  saved: GroupSettingsDto | undefined
  draft: GroupSettingsDraft | undefined
  setSaved: Dispatch<SetStateAction<GroupSettingsDto | undefined>>
  setDraft: Dispatch<SetStateAction<GroupSettingsDraft | undefined>>
  setPending: Dispatch<SetStateAction<boolean>>
  setEnabledPending: Dispatch<SetStateAction<boolean>>
  setDeleted: Dispatch<SetStateAction<boolean>>
  error: string
  savedFeedback: boolean
  setError: (message: string) => void
  setRecovery: (recovery: 'checking' | 'failed' | 'review' | null) => void
  setForceSiteRootConfirmation: (value: boolean) => void
  clearSavedFeedback: () => void
  showSavedFeedback: () => void
  patch: ReturnType<typeof buildGroupSettingsPatch>
  proxyState: ReturnType<typeof useGroupProxyDraft>['proxyState']
  mutationPending: boolean
  valid: boolean
  dirty: boolean
  recovery: 'checking' | 'failed' | 'review' | null
  enabledPending: boolean
  channelParamsDisabled: boolean
  displayedHeaderRules: ReturnType<typeof useGroupOverrideFlags>['displayedHeaderRules']
  stateRef: ReturnType<typeof useGroupSettingsEditorSync>['stateRef']
  consumeCurrentQuery: () => void
  resetSavedDraft: (settings: GroupSettingsDto) => void
  invalidateBaseURLTest: () => void
  updateParam: ReturnType<typeof useGroupSettingsFieldsMutators>['updateParam']
}

function useGroupSettingsEditorActions({
  apiClient,
  queryClient,
  t,
  groupId,
  onStateChange,
  ref,
  saved,
  draft,
  setSaved,
  setDraft,
  setPending,
  setEnabledPending,
  setDeleted,
  error,
  savedFeedback,
  setError,
  setRecovery,
  setForceSiteRootConfirmation,
  clearSavedFeedback,
  showSavedFeedback,
  patch,
  proxyState,
  mutationPending,
  valid,
  dirty,
  recovery,
  enabledPending,
  channelParamsDisabled,
  displayedHeaderRules,
  stateRef,
  consumeCurrentQuery,
  resetSavedDraft,
  invalidateBaseURLTest,
  updateParam,
}: GroupSettingsEditorActionsInput) {
  const controllerRef = useRef<AbortController | undefined>(undefined)
  function requestSave(): void {
    if (!dirty || !valid || stateRef.current.mutationPending || recovery !== null) return
    void save()
  }

  async function save(): Promise<void> {
    if (!saved || !draft || stateRef.current.mutationPending || !valid) return
    const active = new AbortController()
    controllerRef.current = active
    await saveGroupSettings({
      apiClient,
      t,
      groupId,
      active,
      patch,
      proxyValue: proxyState.dirty ? proxyState.value : undefined,
      isCurrent: () => controllerRef.current === active,
      clearController: () => {
        controllerRef.current = undefined
      },
      setPending,
      clearSavedFeedback,
      setError,
      clearConfirmation: () => setForceSiteRootConfirmation(false),
      requireConfirmation: () => {
        setForceSiteRootConfirmation(true)
        setDraft((current) => (current ? { ...current, confirmSiteRootChange: false } : current))
      },
      resetSavedDraft,
      cacheResult: (result) => cacheGroupSettings(queryClient, groupId, result),
      invalidateDependents: () => invalidateGroupSettingsDependents(queryClient, groupId),
      showSavedFeedback,
    })
  }

  function discard(): void {
    if (!saved || stateRef.current.mutationPending || (recovery !== null && recovery !== 'review'))
      return
    setError('')
    setForceSiteRootConfirmation(false)
    clearSavedFeedback()
    setRecovery(null)
    resetSavedDraft(saved)
    consumeCurrentQuery()
  }

  // 分组总闸不再走表单草稿：它是立即生效的动作，语义与调度页条目开关一致。
  // 成功后只同步 enabled 字段，保留用户在表单里尚未保存的其它改动。
  async function setGroupEnabled(next: boolean): Promise<void> {
    const base = saved
    if (!base || enabledPending || next === base.enabled) return
    await toggleGroupEnabled({
      apiClient,
      queryClient,
      t,
      groupId,
      next,
      saveEnabled: setSaved,
      clearDraftEnabled: () =>
        setDraft((current) => (current ? { ...current, enabled: next } : current)),
      setEnabledPending,
      setError,
    })
  }

  function onDeleted(): void {
    setDeleted(true)
    setError('')
  }

  async function recoverCombined(): Promise<void> {
    setRecovery('checking')
    try {
      const result = await getGroupSettings(apiClient, groupId)
      await cacheRecoveredGroupSettings(queryClient, groupId, result)
      // Update the discard baseline, but retain the draft until the user reviews it.
      setSaved(result)
      setRecovery('review')
    } catch {
      setRecovery('failed')
    }
  }

  function headerSummary(): string {
    return t('group.settings.runtime.headerSummary', {
      set: Object.keys(displayedHeaderRules.set).length,
      default: Object.keys(displayedHeaderRules.default).length,
      remove: displayedHeaderRules.remove.length,
    })
  }

  function applyBaseURLSuggestion(baseURL: string): void {
    if (mutationPending || channelParamsDisabled || !draft) return
    invalidateBaseURLTest()
    updateParam('base_url', baseURL)
  }

  useImperativeHandle(ref, () => ({
    requestSave,
    discard,
    recoverCombined,
    prepareCombined: () =>
      !saved || !draft || !valid || stateRef.current.mutationPending || recovery !== null
        ? undefined
        : {
            ...patch,
            ...(proxyState.dirty && proxyState.value !== undefined
              ? { proxy: proxyState.value }
              : {}),
          },
    acceptCombined: async (result) => {
      setForceSiteRootConfirmation(false)
      setError('')
      await cacheRecoveredGroupSettings(queryClient, groupId, result)
      resetSavedDraft(result)
      await invalidateGroupSettingsDependents(queryClient, groupId)
      showSavedFeedback()
    },
    failCombined: (cause) => {
      if (cause instanceof ApiError && cause.code === 'SITE_ROOT_CHANGE_CONFIRMATION_REQUIRED') {
        setForceSiteRootConfirmation(true)
        setDraft((current) => (current ? { ...current, confirmSiteRootChange: false } : current))
        setError(t('siteAccess.confirmError'))
      } else setError(t('group.settings.saveFailed'))
    },
  }))

  useGroupSettingsEditorReport(onStateChange, {
    dirty,
    reviewing: recovery === 'review',
    pending: mutationPending,
    error,
    saved: savedFeedback,
    valid,
    invalidRecovery: recovery !== null,
    channelId: draft?.channel_id,
  })

  useEffect(
    () => () => {
      controllerRef.current?.abort()
    },
    [],
  )

  return {
    requestSave,
    discard,
    recoverCombined,
    onDeleted,
    setGroupEnabled,
    headerSummary,
    applyBaseURLSuggestion,
  }
}

type SettingsViewProps = {
  unified: boolean
  recovery: 'checking' | 'failed' | 'review' | null
  recoverCombined: () => Promise<void>
  refreshing: boolean
  loading: boolean
  failed: boolean
  retry: () => void
  unsavedChangesDialog: ReactNode
  editor: ComponentProps<typeof GroupSettingsView>['editor']
}

function SettingsView({
  unified,
  recovery,
  recoverCombined,
  refreshing,
  loading,
  failed,
  retry,
  unsavedChangesDialog,
  editor,
}: SettingsViewProps) {
  return (
    <GroupSettingsView
      unified={unified}
      recovery={recovery}
      recoverCombined={recoverCombined}
      refreshing={refreshing}
      loading={loading}
      failed={failed}
      retry={retry}
      unsavedChangesDialog={unsavedChangesDialog}
      editor={editor}
    />
  )
}

type GroupSettingsTabProps = {
  groupId: number
  unified?: boolean
  blocked?: boolean
  advancedFooter?: ReactNode
  onStateChange: (state: GroupEditorState) => void
  ref?: Ref<GroupSettingsEditorHandle>
}

function useGroupSettingsEditorModel({
  groupId,
  unified = false,
  blocked = false,
  advancedFooter,
  onStateChange,
  ref,
}: GroupSettingsTabProps) {
  const t = useT()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const query = useQuery(groupSettingsQueryOptions(apiClient, groupId))
  const modelsQuery = useQuery(groupModelsQueryOptions(apiClient, groupId))
  const channelsQuery = useQuery(channelsQueryOptions(apiClient, ''))
  const initialLoading = useStableLoading(query.isPending && query.data === undefined)
  const queryRefreshing = query.data !== undefined && query.isFetching
  const [saved, setSaved] = useState<GroupSettingsDto | undefined>(undefined)
  const [draft, setDraft] = useState<GroupSettingsDraft | undefined>(undefined)
  const [pending, setPending] = useState(false)
  const [enabledPending, setEnabledPending] = useState(false)
  const [deletePending, setDeletePending] = useState(false)
  const [deleted, setDeleted] = useState(false)
  const [error, setError] = useState('')
  const [recovery, setRecovery] = useState<'checking' | 'failed' | 'review' | null>(null)
  const [forceSiteRootConfirmation, setForceSiteRootConfirmation] = useState(false)
  const [connectionPanelOpen, setConnectionPanelOpen] = useState(false)
  const [headerRulesValid, setHeaderRulesValid] = useState(true)
  const [headerRulesInvalidEdits, setHeaderRulesInvalidEdits] = useState(false)
  const [headerRulesEditorRevision, setHeaderRulesEditorRevision] = useState(0)
  const [parameterOverridesValid, setParameterOverridesValid] = useState<boolean>()
  const [parameterOverridesInvalidEdits, setParameterOverridesInvalidEdits] = useState(false)
  const [parameterOverridesEditorRevision, setParameterOverridesEditorRevision] = useState(0)
  const {
    value: savedFeedback,
    clear: clearSavedFeedback,
    show: showSavedFeedback,
  } = useTransientFlag(1_600)

  const headerActionsTarget = usePortalTarget('group-header-actions')
  const advancedTarget = usePortalTarget('group-settings-advanced-target')

  const selectedChannel = channelsQuery.data?.items.find(
    ({ channel_id }) => channel_id === draft?.channel_id,
  )
  const channelParamFields: ChannelFieldDto[] = selectedChannel?.param_fields ?? []
  const channelParamsDisabled = selectedChannel === undefined
  const proxySupported = selectedChannel?.capabilities.outbound_proxy ?? false
  const parameterOverrideProtocols = selectParameterOverrideProtocols(selectedChannel)

  const proxyDraft = useGroupProxyDraft({ saved, proxySupported, t })
  const {
    proxyMode,
    proxyEndpoint,
    setProxyEndpoint,
    proxyState,
    proxyOverridden,
    proxyPendingRestore,
    proxyValue,
    toggleProxyOverride,
  } = proxyDraft
  const resetProxyDraft: typeof proxyDraft.resetProxyDraft = (mode) =>
    proxyDraft.resetProxyDraft(mode)

  const patch =
    saved && draft ? buildGroupSettingsPatch(saved, draft, forceSiteRootConfirmation) : {}
  const dirty = isDraftDirty({
    deleted,
    patch,
    headerRulesInvalidEdits,
    parameterOverridesInvalidEdits,
    proxyDirty: proxyState.dirty,
  })
  const mutationPending = pending || deletePending || blocked

  const {
    nameError,
    paramErrors,
    timeoutValid,
    policyCountsValid,
    rootConfirmationRequired,
    siteAccessInvalid,
    connectionSiteAccessMissing,
    providerUrlInvalid,
  } = validateGroupSettingsDraft(saved, draft, channelParamFields, forceSiteRootConfirmation, t)
  const {
    form: connectionTestForm,
    closeTemporaryKey,
    invalidateBaseURLTest,
    resetResult: resetConnectionTestResult,
  } = useGroupConnectionTest({
    apiClient,
    t,
    groupId,
    saved,
    draft,
    selectedChannel,
    proxyState,
    proxyPendingRestore,
    proxySupported,
    mutationPending,
  })

  const {
    isPendingRestore,
    headerRulesOverridden,
    headerRulesPendingRestore,
    displayedHeaderRules,
    affinity,
    websocket,
    reasoningStatusFilter,
  } = useGroupOverrideFlags(saved, draft, t)

  const valid = isDraftValid({
    providerUrlInvalid,
    siteAccessInvalid,
    rootConfirmationRequired,
    nameError,
    paramErrors,
    timeoutValid,
    policyCountsValid,
    ...editorValidity(draft, displayedHeaderRules, headerRulesValid, parameterOverridesValid, t),
    proxyInvalid: proxyState.invalid,
  })

  const {
    updateParam,
    selectChannel,
    setTimeoutOverride,
    setTimeoutValue,
    setPolicyCountOverride,
    setPolicyCountValue,
    policyCountError,
  } = useGroupSettingsFieldsMutators({
    saved,
    draft,
    setDraft,
    isMutationPending: () => stateRef.current.mutationPending,
    t,
  })

  const {
    updateHeaderRules,
    toggleHeaderRulesOverride,
    updateParameterOverrides,
    toggleAffinityOverride,
    setAffinityValue,
    toggleWebsocketOverride,
    setWebsocketValue,
    toggleReasoningStatusFilterOverride,
    setReasoningStatusFilterValue,
  } = useGroupSettingsOverrideMutators({
    saved,
    setDraft,
    overridden: {
      headerRules: headerRulesOverridden,
      affinity: affinity.overridden,
      websocket: websocket.overridden,
      reasoningStatusFilter: reasoningStatusFilter.overridden,
    },
    onHeaderRulesReset: () => {
      setHeaderRulesValid(true)
      setHeaderRulesInvalidEdits(false)
      setHeaderRulesEditorRevision((rev) => rev + 1)
    },
  })

  function resetSavedDraft(settings: GroupSettingsDto): void {
    setSaved(settings)
    setDraft(createGroupSettingsDraft(settings))
    resetConnectionTestResult()
    setHeaderRulesValid(true)
    setHeaderRulesInvalidEdits(false)
    setHeaderRulesEditorRevision((rev) => rev + 1)
    setParameterOverridesValid(undefined)
    setParameterOverridesInvalidEdits(false)
    setParameterOverridesEditorRevision((rev) => rev + 1)
    resetProxyDraft(settings.proxy.configured_mode)
  }

  const { unsavedChangesDialog, consumeCurrentQuery, stateRef } = useGroupSettingsEditorSync({
    saved,
    queryData: query.data,
    dirty,
    mutationPending,
    deleted,
    blocked,
    unified,
    resetSavedDraft,
    clearSavedFeedback,
  })
  const {
    requestSave,
    discard,
    recoverCombined,
    onDeleted,
    setGroupEnabled,
    headerSummary,
    applyBaseURLSuggestion,
  } = useGroupSettingsEditorActions({
    apiClient,
    queryClient,
    t,
    groupId,
    onStateChange,
    ref,
    saved,
    draft,
    setSaved,
    setDraft,
    setPending,
    setEnabledPending,
    setDeleted,
    error,
    savedFeedback,
    setError,
    setRecovery,
    setForceSiteRootConfirmation,
    clearSavedFeedback,
    showSavedFeedback,
    patch,
    proxyState,
    mutationPending,
    valid,
    dirty,
    recovery,
    enabledPending,
    channelParamsDisabled,
    displayedHeaderRules,
    stateRef,
    consumeCurrentQuery,
    resetSavedDraft,
    invalidateBaseURLTest,
    updateParam,
  })

  function baseFormProps(saved: GroupSettingsDto, draft: GroupSettingsDraft) {
    return {
      channelId: draft.channel_id,
      channels: channelsQuery.data?.items ?? [],
      selectedChannel: selectedChannel ?? null,
      channelsLoading: channelsQuery.isFetching,
      channelsError: channelsQuery.isError,
      paramFields: channelParamFields,
      params: draft.params,
      name: draft.name,
      ...connectionTestForm,
      savedCredentialUnavailable: saved.channel_id !== draft.channel_id,

      onApplyBaseURLSuggestion: applyBaseURLSuggestion,
      enabled: saved.enabled,
      pending: mutationPending,
      paramsDisabled: channelParamsDisabled,
      nameError,
      paramErrors,
      onParamChange: updateParam,
      onChannelSelect: selectChannel,
      onChannelsRetry: () => void channelsQuery.refetch(),
      onNameChange: (value: string) =>
        setDraft((current) => (current ? { ...current, name: value } : current)),
      onSetEnabled: (value: boolean) => void setGroupEnabled(value),
    }
  }

  function onConnectionPanelChange(open: boolean) {
    closeTemporaryKey()
    setConnectionPanelOpen(open)
  }

  const editor =
    saved && draft
      ? {
          unified,
          error,
          siteAccessInvalid,
          connectionSiteAccessMissing,
          rootConfirmationRequired,
          channelParamsDisabled,
          connectionPanelOpen,
          onConnectionPanelChange,
          form: baseFormProps(saved, draft),
          enabledPending,
          headerActionsTarget,
          advanced: (
            <AdvancedPanel
              standalone={unified}
              footer={advancedFooter}
              saved={saved}
              draft={draft}
              pending={mutationPending}
              proxy={{
                mode: proxyMode,
                endpoint: proxyEndpoint,
                supported: proxySupported,
                overridden: proxyOverridden,
                pendingRestore: proxyPendingRestore,
                value: proxyValue,
                disabled: mutationPending || selectedChannel === undefined || !proxySupported,
              }}
              onProxyModeChange={resetProxyDraft}
              onProxyEndpointChange={setProxyEndpoint}
              onToggleProxy={toggleProxyOverride}
              websocket={{
                overridden: websocket.overridden,
                pendingRestore: websocket.pendingRestore,
                label: websocket.label,
              }}
              onToggleWebsocket={toggleWebsocketOverride}
              onSetWebsocket={setWebsocketValue}
              reasoningStatusFilter={{
                overridden: reasoningStatusFilter.overridden,
                label: reasoningStatusFilter.label,
              }}
              onToggleReasoningStatusFilter={toggleReasoningStatusFilterOverride}
              onSetReasoningStatusFilter={setReasoningStatusFilterValue}
              affinity={{
                overridden: affinity.overridden,
                pendingRestore: affinity.pendingRestore,
                label: affinity.label,
              }}
              onToggleAffinity={toggleAffinityOverride}
              onSetAffinity={setAffinityValue}
              isPendingRestore={isPendingRestore}
              onSetTimeoutOverride={setTimeoutOverride}
              onSetTimeoutValue={setTimeoutValue}
              onSetPolicyCountOverride={setPolicyCountOverride}
              onSetPolicyCountValue={setPolicyCountValue}
              onPolicyCountError={policyCountError}
              parameterOverrides={{
                revision: parameterOverridesEditorRevision,
                protocols: parameterOverrideProtocols,
                models: modelsQuery.data?.items ?? [],
                onValidChange: setParameterOverridesValid,
                onInvalidEditsChange: setParameterOverridesInvalidEdits,
                onChange: updateParameterOverrides,
              }}
              headerRules={{
                overridden: headerRulesOverridden,
                pendingRestore: headerRulesPendingRestore,
                revision: headerRulesEditorRevision,
                value: displayedHeaderRules,
                summary: headerSummary(),
                onToggle: toggleHeaderRulesOverride,
                onValidChange: setHeaderRulesValid,
                onInvalidEditsChange: setHeaderRulesInvalidEdits,
                onChange: updateHeaderRules,
              }}
              portal={unified}
              portalTarget={advancedTarget}
            />
          ),
          siteAccess: {
            groupId,
            providerUrlInvalid,
            saved,
            draft,
            access: query.data?.site_access ?? saved.site_access,
            forceConfirmation: forceSiteRootConfirmation,
            disabled: mutationPending,
            onChange: (value: Partial<GroupSettingsDraft>) =>
              setDraft((current) => (current ? { ...current, ...value } : current)),
          },
          saveBar: {
            groupId,
            groupName: saved.name,
            dirty,
            pending,
            blocked: mutationPending,
            error,
            savedFeedback,
            valid,
            deletePending,
            deleted,
            onDeletePendingChange: setDeletePending,
            onDeleted,
            onDiscard: discard,
            onSave: requestSave,
          },
        }
      : null

  return {
    unified,
    recovery,
    recoverCombined,
    queryRefreshing,
    initialLoading,
    query,
    unsavedChangesDialog,
    editor,
  }
}

export function GroupSettingsTab(props: GroupSettingsTabProps) {
  const model = useGroupSettingsEditorModel(props)
  return (
    <SettingsView
      unified={model.unified}
      recovery={model.recovery}
      recoverCombined={model.recoverCombined}
      refreshing={model.queryRefreshing}
      loading={(model.query.isPending && !model.query.data) || model.initialLoading}
      failed={model.query.isError && !model.query.data}
      retry={() => void model.query.refetch()}
      unsavedChangesDialog={model.unsavedChangesDialog}
      editor={model.editor}
    />
  )
}
