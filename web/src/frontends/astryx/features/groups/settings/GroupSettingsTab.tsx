import { Button, EmptyState, Skeleton } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { RefreshCw, Settings, TriangleAlert } from 'lucide-react'
import { useEffect, useImperativeHandle, useRef, useState, type ReactNode, type Ref } from 'react'
import { createPortal } from 'react-dom'
import { Dialog, DialogHeader } from '@astryxdesign/core/Dialog'

import type { AccessProtocol, GroupSettingsDto, ProxyConfigInput } from '@shared/control/types'
import type { ChannelFieldDto } from '@shared/control/resources/channels'
import { channelsQueryOptions } from '@shared/control/resources/channels'

import {
  cacheGroupSettings,
  cacheRecoveredGroupSettings,
  discoverModels,
  getGroupSettings,
  groupModelsQueryOptions,
  groupSettingsQueryOptions,
  invalidateGroupSettingsDependents,
  updateGroupSettings,
  type ModelDiscoveryBaseURLSuggestion,
  type ModelDiscoveryRequest,
} from '@shared/control/resources/groups'
import { ApiError, RequestCancelledError } from '@shared/http/errors'
import {
  expectsVersionedModelListPath,
  hasUpstreamBaseURLVersionMismatch,
  isValidUpstreamBaseURL,
  previewModelListRequestURL,
} from '@shared/lib/upstream-base-url'

import { useStableLoading } from '../../../app/collection-loading'
import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { usePortalTarget } from '../../../app/use-portal-target'
import { useTransientFlag } from '../../../app/use-transient-flag'
import { useUnsavedChanges } from '../../../app/use-unsaved-changes'
import { InlineNotice } from '../../../components/InlineNotice'
import { SectionHeader } from '../../../components/SectionHeader'
import type { GroupSettingsEditorHandle, GroupEditorState } from '../editor-handles'
import { GroupSettingsAdvanced } from './GroupSettingsAdvanced'
import { GroupSettingsBaseForm } from './GroupSettingsBaseForm'
import { GroupSettingsSiteAccessSection } from './GroupSettingsSiteAccessSection'
import { GroupSettingsSaveBar } from './GroupSettingsSaveBar'
import { useGroupOverrideFlags, useGroupProxyDraft } from './use-group-settings-overrides'
import {
  useGroupSettingsFieldsMutators,
  useGroupSettingsOverrideMutators,
} from './use-group-settings-mutators'
import {
  buildGroupSettingsPatch,
  createGroupSettingsDraft,
  groupPolicyCountKeys,
  groupTimeoutKeys,
  requiresSiteRootConfirmation,
  extractSiteRootUrl,
  isValidProviderUrlForWrite,
  type GroupSettingsDraft,
} from '@shared/domain/groups/settings/group-settings-patch'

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
export function GroupSettingsTab({
  groupId,
  unified = false,
  blocked = false,
  advancedFooter,
  onStateChange,
  ref,
}: {
  groupId: number
  unified?: boolean
  blocked?: boolean
  advancedFooter?: ReactNode
  onStateChange(state: GroupEditorState): void
  ref?: Ref<GroupSettingsEditorHandle>
}) {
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
  const [testCredential, setTestCredential] = useState('')
  const [temporaryKeyOpen, setTemporaryKeyOpen] = useState(false)
  const [connectionPanelOpen, setConnectionPanelOpen] = useState(false)
  const [baseURLTestPending, setBaseURLTestPending] = useState(false)
  const [baseURLTestResult, setBaseURLTestResult] = useState<'success' | 'error' | null>(null)
  const [baseURLSuggestion, setBaseURLSuggestion] =
    useState<ModelDiscoveryBaseURLSuggestion | null>(null)
  const [headerRulesValid, setHeaderRulesValid] = useState(true)
  const [headerRulesInvalidEdits, setHeaderRulesInvalidEdits] = useState(false)
  const [headerRulesEditorRevision, setHeaderRulesEditorRevision] = useState(0)
  const [parameterOverridesValid, setParameterOverridesValid] = useState(true)
  const [parameterOverridesInvalidEdits, setParameterOverridesInvalidEdits] = useState(false)
  const [parameterOverridesEditorRevision, setParameterOverridesEditorRevision] = useState(0)
  const {
    value: savedFeedback,
    clear: clearSavedFeedback,
    show: showSavedFeedback,
  } = useTransientFlag(1_600)
  const controllerRef = useRef<AbortController | undefined>(undefined)
  const baseURLTestControllerRef = useRef<AbortController | undefined>(undefined)
  const baseURLTestIdentityRef = useRef(0)

  const headerActionsTarget = usePortalTarget('group-header-actions')
  const advancedTarget = usePortalTarget('group-settings-advanced-target')
  const [siteAccessSummary, setSiteAccessSummary] = useState<ReactNode>(null)

  const renderedSummaryKeyRef = useRef('')
  const renderSiteAccessSummary = (summary: ReactNode, key: string): ReactNode => {
    if (key !== renderedSummaryKeyRef.current) {
      renderedSummaryKeyRef.current = key
      if (unified) queueMicrotask(() => setSiteAccessSummary(summary))
    }
    return null
  }

  const timeoutKeys = groupTimeoutKeys
  const policyCountKeys = groupPolicyCountKeys

  const selectedChannel = channelsQuery.data?.items.find(
    ({ channel_id }) => channel_id === draft?.channel_id,
  )
  const channelParamFields: ChannelFieldDto[] = selectedChannel?.param_fields ?? []
  const channelParamsDisabled = selectedChannel === undefined
  const proxySupported = selectedChannel?.capabilities.outbound_proxy ?? false
  const parameterOverrideProtocols: AccessProtocol[] = [
    ...new Set(
      (selectedChannel?.routes ?? [])
        .filter(({ operation }) => parameterOverrideOperations.has(operation))
        .map(({ client_protocol }) => client_protocol),
    ),
  ]

  const {
    proxyMode,
    proxyEndpoint,
    setProxyEndpoint,
    proxyState,
    proxyOverridden,
    proxyPendingRestore,
    proxyValue,
    toggleProxyOverride,
    resetProxyDraft,
  } = useGroupProxyDraft({ saved, proxySupported, t })

  const patch =
    saved && draft ? buildGroupSettingsPatch(saved, draft, forceSiteRootConfirmation) : {}
  const effectiveChannelId = draft?.channel_id ?? ''
  const baseURLPreview = previewModelListRequestURL({
    channelId: effectiveChannelId,
    baseURL: draft?.params.base_url ?? '',
    defaultBaseURL: selectedChannel?.default_base_url ?? '',
  })
  const baseURLVersionWarning =
    draft && selectedChannel && isValidUpstreamBaseURL(draft.params.base_url ?? '')
      ? hasUpstreamBaseURLVersionMismatch(
          selectedChannel.default_base_url,
          draft.params.base_url ?? '',
          effectiveChannelId,
        )
        ? t('group.settings.baseURLHint.versionWarning')
        : undefined
      : undefined

  /**
   * A saved direct override and an unauthenticated custom URL are safe to reuse for a
   * draft test. Saved custom URLs with credentials are redacted, and a pending restore
   * would send a proxy that the current draft is about to drop; both require an explicit
   * draft proxy.
   */
  const baseURLTestProxy: ProxyConfigInput | undefined = (() => {
    if (proxyState.dirty) {
      return proxyState.value ?? undefined
    }
    return undefined
  })()
  const baseURLTestHint = (() => {
    if (!draft || !proxySupported || !saved) return undefined
    if (proxyPendingRestore || (proxyState.dirty && (proxyState.invalid || !proxyState.value))) {
      return t('group.settings.baseURLHint.proxyUnavailable')
    }
    return undefined
  })()
  const baseURLMigrationWarning =
    saved && draft && baseURLPreview && saved.channel_id !== draft.channel_id
      ? expectsVersionedModelListPath(saved.channel_id) !==
        expectsVersionedModelListPath(draft.channel_id)
        ? t('group.settings.baseURLHint.migration')
        : undefined
      : undefined

  const dirty =
    !deleted &&
    (Object.keys(patch).length > 0 ||
      headerRulesInvalidEdits ||
      parameterOverridesInvalidEdits ||
      proxyState.dirty)
  const mutationPending = pending || deletePending || blocked

  const nameError = draft?.name.trim() ? '' : t('group.settings.base.nameError')
  const paramErrors: Record<string, string> = {}
  for (const field of channelParamFields) {
    const value = draft?.params[field.key]?.trim() ?? ''
    if (field.required && !value) {
      paramErrors[field.key] = t('group.settings.base.paramRequired', { field: field.label })
    } else if (field.input_kind === 'url' && value && !isValidUpstreamBaseURL(value)) {
      paramErrors[field.key] = t('group.settings.base.upstreamUrlError')
    }
  }
  const timeoutValid = timeoutKeys.every((key) => {
    const value = draft?.overrides[key]
    return value === undefined || (Number.isSafeInteger(value) && value > 0)
  })
  const policyCountsValid = policyCountKeys.every((key) => {
    const value = draft?.overrides[key]
    return value === undefined || (Number.isSafeInteger(value) && value >= 0)
  })
  const rootConfirmationRequired =
    !!saved &&
    !!draft &&
    (forceSiteRootConfirmation || requiresSiteRootConfirmation(saved, draft)) &&
    !draft.clearSiteAccessToken &&
    !draft.siteAccessToken.trim() &&
    !draft.confirmSiteRootChange
  const siteAccessInvalid =
    !!saved &&
    !!draft &&
    ((saved.site_access.token_configured && !draft.clearSiteAccessToken) ||
      !!draft.siteAccessToken.trim()) &&
    (!draft.siteUserId.trim() || !extractSiteRootUrl(draft.provider_url ?? ''))
  const siteAccessMissingLabels =
    draft === undefined
      ? []
      : [
          ...(!draft.siteUserId.trim() ? [t('siteAccess.userId')] : []),
          ...(!extractSiteRootUrl(draft.provider_url ?? '')
            ? [t('siteAccess.missingRoot')]
            : []),
        ]
  const connectionSiteAccessMissing =
    siteAccessMissingLabels.length === 2
      ? t('siteAccess.required')
      : siteAccessMissingLabels[0]
  const providerUrlInvalid =
    !!draft?.provider_url?.trim() &&
    (draft.provider_url !== saved?.provider_url ||
      (!draft.clearSiteAccessToken &&
        (!!draft.siteAccessToken.trim() ||
          (saved?.site_access.token_configured &&
            draft.siteUserId.trim() !== saved.site_access.user_id)))) &&
    !isValidProviderUrlForWrite(draft.provider_url)
  const valid =
    !providerUrlInvalid &&
    !siteAccessInvalid &&
    !rootConfirmationRequired &&
    !nameError &&
    Object.keys(paramErrors).length === 0 &&
    timeoutValid &&
    policyCountsValid &&
    headerRulesValid &&
    parameterOverridesValid &&
    !proxyState.invalid

  const {
    isPendingRestore,
    headerRulesOverridden,
    headerRulesPendingRestore,
    displayedHeaderRules,
    affinity,
    websocket,
    reasoningStatusFilter,
  } = useGroupOverrideFlags(saved, draft, t)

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
    setTestCredential('')
    setBaseURLTestResult(null)
    setBaseURLSuggestion(null)
    setHeaderRulesValid(true)
    setHeaderRulesInvalidEdits(false)
    setHeaderRulesEditorRevision((rev) => rev + 1)
    setParameterOverridesValid(true)
    setParameterOverridesInvalidEdits(false)
    setParameterOverridesEditorRevision((rev) => rev + 1)
    resetProxyDraft(settings.proxy.configured_mode)
  }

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
    allowRouteUpdate: (current, next) => {
      const sameGroup =
        current.routeId === next.routeId && String(current.params.id) === String(next.params.id)
      if (!sameGroup) return false
      const nextTab = typeof next.search.tab === 'string' ? next.search.tab : undefined
      const currentTab = typeof current.search.tab === 'string' ? current.search.tab : undefined
      if (unified) return nextTab !== 'credentials'
      return nextTab === 'settings' && currentTab === 'settings'
    },
  })

  const onStateChangeRef = useRef(onStateChange)

  // Sync pass — must run before every effect that reads the refs above.
  useEffect(() => {
    resetSavedDraftRef.current = resetSavedDraft
    stateRef.current = { dirty, mutationPending, deleted, blocked }
    savedRef.current = saved
    consumeCurrentQueryRef.current = consumeCurrentQuery
    onStateChangeRef.current = onStateChange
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

  function requestSave(): void {
    if (!dirty || !valid || stateRef.current.mutationPending || recovery !== null) return
    void save()
  }

  async function save(): Promise<void> {
    if (!saved || !draft || stateRef.current.mutationPending || !valid) return
    const active = new AbortController()
    controllerRef.current = active
    setPending(true)
    clearSavedFeedback()
    setError('')
    try {
      const body = {
        ...patch,
        ...(proxyState.dirty && proxyState.value !== undefined ? { proxy: proxyState.value } : {}),
      }
      const result = await updateGroupSettings(apiClient, groupId, body, active.signal)
      if (controllerRef.current !== active) return
      setForceSiteRootConfirmation(false)
      resetSavedDraft(result)
      cacheGroupSettings(queryClient, groupId, result)
      await invalidateGroupSettingsDependents(queryClient, groupId)
      showSavedFeedback()
    } catch (cause: unknown) {
      if (cause instanceof RequestCancelledError || controllerRef.current !== active) return
      if (cause instanceof ApiError && cause.code === 'SITE_ROOT_CHANGE_CONFIRMATION_REQUIRED') {
        setForceSiteRootConfirmation(true)
        setDraft((current) => (current ? { ...current, confirmSiteRootChange: false } : current))
        setError(t('siteAccess.confirmError'))
      } else setError(t('group.settings.saveFailed'))
    } finally {
      if (controllerRef.current === active) {
        controllerRef.current = undefined
        setPending(false)
      }
    }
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
    setEnabledPending(true)
    setError('')
    try {
      const result = await updateGroupSettings(apiClient, groupId, { enabled: next })
      setSaved(result)
      setDraft((current) => (current ? { ...current, enabled: result.enabled } : current))
      cacheGroupSettings(queryClient, groupId, result)
      await invalidateGroupSettingsDependents(queryClient, groupId)
    } catch {
      setError(t('group.settings.saveFailed'))
    } finally {
      setEnabledPending(false)
    }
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
      remove: displayedHeaderRules.remove.length,
    })
  }

  function cancelBaseURLTest(): void {
    baseURLTestControllerRef.current?.abort()
    baseURLTestControllerRef.current = undefined
  }

  function invalidateBaseURLTest(): void {
    cancelBaseURLTest()
    baseURLTestIdentityRef.current++
    setBaseURLTestPending(false)
    setBaseURLTestResult(null)
    setBaseURLSuggestion(null)
  }

  function startBaseURLTest(temporaryCredentialInput = ''): void {
    if (!draft || !effectiveChannelId || baseURLTestPending || mutationPending) {
      return
    }
    const temporaryCredential = temporaryCredentialInput.trim()
    if (!temporaryCredential && saved && saved.channel_id !== effectiveChannelId) {
      setBaseURLTestResult('error')
      return
    }
    const request: ModelDiscoveryRequest =
      temporaryCredential === ''
        ? {
            group_id: groupId,
            connection_test: true,
            channel_id: effectiveChannelId,
            params: draft.params,
            credentials_mode: 'saved',
            ...(baseURLTestProxy === undefined ? {} : { proxy: baseURLTestProxy }),
          }
        : {
            group_id: groupId,
            connection_test: true,
            channel_id: effectiveChannelId,
            params: draft.params,
            credentials: temporaryCredential,
            credentials_mode: 'temporary',
            ...(baseURLTestProxy === undefined ? {} : { proxy: baseURLTestProxy }),
          }
    cancelBaseURLTest()
    const controller = new AbortController()
    baseURLTestControllerRef.current = controller
    const identity = ++baseURLTestIdentityRef.current
    setBaseURLTestPending(true)
    setBaseURLTestResult(null)
    setBaseURLSuggestion(null)
    setTemporaryKeyOpen(false)
    setTestCredential('')
    void runBaseURLTest(request, controller, identity)
  }

  async function runBaseURLTest(
    request: ModelDiscoveryRequest,
    controller: AbortController,
    identity: number,
  ): Promise<void> {
    try {
      const result = await discoverModels(apiClient, request, controller.signal)
      if (
        baseURLTestIdentityRef.current !== identity ||
        baseURLTestControllerRef.current !== controller ||
        controller.signal.aborted
      ) {
        return
      }
      setBaseURLSuggestion(result.base_url_suggestion ?? null)
      if (!result.base_url_suggestion) {
        setBaseURLTestResult('success')
      }
    } catch (cause: unknown) {
      if (
        cause instanceof RequestCancelledError ||
        baseURLTestIdentityRef.current !== identity ||
        baseURLTestControllerRef.current !== controller ||
        controller.signal.aborted
      ) {
        return
      }
      setBaseURLTestResult('error')
    } finally {
      if (
        baseURLTestIdentityRef.current === identity &&
        baseURLTestControllerRef.current === controller &&
        !controller.signal.aborted
      ) {
        baseURLTestControllerRef.current = undefined
        setBaseURLTestPending(false)
      }
    }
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

  // Classic watch([dirty, mutationPending, error, savedFeedback, valid]):
  // report aggregate state to the host's unified save bar.
  useEffect(() => {
    onStateChangeRef.current({
      dirty: dirty || recovery === 'review',
      pending: mutationPending,
      error,
      saved: savedFeedback,
      invalid: !valid || recovery !== null,
      channelId: draft?.channel_id,
    })
  }, [dirty, mutationPending, error, savedFeedback, valid, draft?.channel_id, recovery])

  useEffect(
    () => () => {
      controllerRef.current?.abort()
      baseURLTestControllerRef.current?.abort()
    },
    [],
  )

  const baseURLTestSignature = JSON.stringify({
    groupId,
    channelId: effectiveChannelId,
    params: draft?.params ?? {},
    proxy: baseURLTestProxy ?? null,
  })
  const previousBaseURLTestSignatureRef = useRef(baseURLTestSignature)
  useEffect(() => {
    if (previousBaseURLTestSignatureRef.current !== baseURLTestSignature) {
      previousBaseURLTestSignatureRef.current = baseURLTestSignature
      invalidateBaseURLTest()
    }
    // invalidateBaseURLTest only touches refs and state setters; signature
    // changes are the sole trigger for invalidation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseURLTestSignature])

  const advanced = saved && draft && (
    <GroupSettingsAdvanced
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
    />
  )

  return (
    <section
      {...stylex.props(styles.root)}
      aria-labelledby={unified ? undefined : 'group-settings-heading'}
      aria-label={unified ? t('group.settings.title') : undefined}
    >
      {!unified && (
        <SectionHeader headingId="group-settings-heading" title={t('group.settings.title')} />
      )}

      {recovery === 'failed' && (
        <div role="alert">
          {t('group.settings.recoveryFailed')}
          <Button size="sm" label={t('common.retry')} onClick={() => void recoverCombined()} />
        </div>
      )}
      {recovery === 'review' && <div role="alert">{t('group.settings.recoveryReview')}</div>}

      {queryRefreshing && (
        <div
          role="status"
          aria-label={t('group.settings.loading')}
          {...stylex.props(styles.refreshing)}
        >
          <RefreshCw size={13} aria-hidden />
        </div>
      )}

      {(query.isPending && !query.data) || initialLoading ? (
        <div
          role="status"
          aria-label={t('group.settings.loading')}
          {...stylex.props(styles.skeleton)}
        >
          <Skeleton height={42} radius={2} />
          <Skeleton height={42} radius={2} />
          <Skeleton height={42} radius={2} />
          <Skeleton height={120} radius={2} />
        </div>
      ) : query.isError && !query.data ? (
        <div role="alert">
          <EmptyState
            title={t('group.settings.loadFailed')}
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
      ) : saved && draft ? (
        <>
          {error !== '' && <InlineNotice tone="danger">{error}</InlineNotice>}
          {siteAccessInvalid && !connectionPanelOpen && connectionSiteAccessMissing && (
            <InlineNotice tone="danger">{connectionSiteAccessMissing}</InlineNotice>
          )}
          {rootConfirmationRequired && (
            <InlineNotice tone="danger">{t('siteAccess.confirmError')}</InlineNotice>
          )}
          {channelParamsDisabled && (
            <InlineNotice
              tone="danger"
              action={
                <Button
                  variant="secondary"
                  size="sm"
                  label={t('common.retry')}
                  onClick={() => void channelsQuery.refetch()}
                />
              }
            >
              {t('group.settings.base.channelCatalogUnavailable')}
            </InlineNotice>
          )}
          <div {...stylex.props(styles.layout)}>
            <div {...stylex.props(styles.content)}>
              <GroupSettingsBaseForm
                section="general"
                showTitle={!unified}
                showDescription={!unified}
                unified={unified}
                hideConnectionFields={unified}
                channelId={draft.channel_id}
                channels={channelsQuery.data?.items ?? []}
                selectedChannel={selectedChannel ?? null}
                channelsLoading={channelsQuery.isFetching}
                channelsError={channelsQuery.isError}
                paramFields={channelParamFields}
                params={draft.params}
                name={draft.name}

                baseURLPreview={
                  baseURLPreview === null
                    ? t('group.settings.baseURLHint.requestPending')
                    : t('group.settings.baseURLHint.request', { url: baseURLPreview })
                }
                baseURLVersionWarning={baseURLVersionWarning}
                baseURLMigrationWarning={baseURLMigrationWarning}
                baseURLSuggestion={baseURLSuggestion}
                baseURLTestPending={baseURLTestPending}
                baseURLTestResult={baseURLTestResult}
                baseURLTestHint={baseURLTestHint}
                savedCredentialUnavailable={!!saved && saved.channel_id !== draft.channel_id}
                temporaryKeyOpen={temporaryKeyOpen}
                onTemporaryKeyOpenChange={(open) => {
                  setTemporaryKeyOpen(open)
                  if (!open) setTestCredential('')
                }}
                temporaryCredential={testCredential}
                onTemporaryCredentialChange={setTestCredential}
                onTestBaseURL={() => startBaseURLTest()}
                onTestBaseURLWithTemporaryKey={() => {
                  if (testCredential.trim()) startBaseURLTest(testCredential)
                }}
                groupConnectionSettings={
                  <Button
                    size="sm"
                    variant="secondary"
                    icon={<Settings size={15} aria-hidden />}
                    label={t('group.settings.baseURLHint.connectionSettings')}
                    isDisabled={!draft || mutationPending}
                    onClick={() => {
                      setTemporaryKeyOpen(false)
                      setTestCredential('')
                      setConnectionPanelOpen(true)
                    }}
                  />
                }
                onApplyBaseURLSuggestion={applyBaseURLSuggestion}

                enabled={saved.enabled}
                enabledPending={enabledPending}
                pending={mutationPending}
                paramsDisabled={channelParamsDisabled}
                nameError={nameError}
                paramErrors={paramErrors}
                headerActionsTarget={unified ? headerActionsTarget : null}
                siteAccessSummary={unified ? siteAccessSummary : null}
                siteAccessFields={
                  <GroupSettingsSiteAccessSection
                    groupId={groupId}
                    providerUrlInvalid={providerUrlInvalid}
                    renderSummary={renderSiteAccessSummary}
                    showCredentials={!unified}
                    showConfirmation={!unified}
                    saved={saved}
                    draft={draft}
                    access={query.data?.site_access ?? saved.site_access}

                    forceConfirmation={forceSiteRootConfirmation}
                    disabled={mutationPending}
                    onChange={(value) =>
                      setDraft((current) => (current ? { ...current, ...value } : current))
                    }
                  />
                }
                onParamChange={updateParam}
                onChannelSelect={selectChannel}
                onChannelsRetry={() => void channelsQuery.refetch()}
                onNameChange={(value) =>
                  setDraft((current) => (current ? { ...current, name: value } : current))
                }

                onSetEnabled={(value) => void setGroupEnabled(value)}
              />

              {unified && advancedTarget ? createPortal(advanced, advancedTarget) : advanced}
            </div>
          </div>
          {unified && connectionPanelOpen && (
            <Dialog
              isOpen={connectionPanelOpen}
              onOpenChange={(open) => {
                if (!open) {
                  setTemporaryKeyOpen(false)
                  setTestCredential('')
                }
                setConnectionPanelOpen(open)
              }}
              width={560}
              aria-label={t('group.settings.baseURLHint.connectionSettings')}
            >
              <DialogHeader
                title={t('group.settings.baseURLHint.connectionSettings')}
                onOpenChange={(open) => {
                  if (!open) {
                    setConnectionPanelOpen(false)
                    setTemporaryKeyOpen(false)
                    setTestCredential('')
                  }
                }}
              />
              <div {...stylex.props(styles.connectionPanel)}>
                {siteAccessInvalid && connectionSiteAccessMissing && (
                  <InlineNotice tone="danger">{connectionSiteAccessMissing}</InlineNotice>
                )}
                <GroupSettingsBaseForm
                  section="general"
                  showTitle={false}
                  showDescription={false}
                  unified={false}
                  channelId={draft.channel_id}
                  channels={channelsQuery.data?.items ?? []}
                  selectedChannel={selectedChannel ?? null}
                  channelsLoading={channelsQuery.isFetching}
                  channelsError={channelsQuery.isError}
                  paramFields={channelParamFields}
                  params={draft.params}
                  name={draft.name}

                  baseURLPreview={
                    baseURLPreview === null
                      ? t('group.settings.baseURLHint.requestPending')
                      : t('group.settings.baseURLHint.request', { url: baseURLPreview })
                  }
                  baseURLVersionWarning={baseURLVersionWarning}
                  baseURLMigrationWarning={baseURLMigrationWarning}
                  baseURLSuggestion={baseURLSuggestion}
                  baseURLTestPending={baseURLTestPending}
                  baseURLTestResult={baseURLTestResult}
                  baseURLTestHint={baseURLTestHint}
                  savedCredentialUnavailable={!!saved && saved.channel_id !== draft.channel_id}
                  temporaryKeyOpen={temporaryKeyOpen}
                  onTemporaryKeyOpenChange={(open) => {
                    setTemporaryKeyOpen(open)
                    if (!open) setTestCredential('')
                  }}
                  temporaryCredential={testCredential}
                  onTemporaryCredentialChange={setTestCredential}
                  onTestBaseURL={() => startBaseURLTest()}
                  onTestBaseURLWithTemporaryKey={() => {
                    if (testCredential.trim()) startBaseURLTest(testCredential)
                  }}
                  connectionPanelOpen
                  onApplyBaseURLSuggestion={applyBaseURLSuggestion}
                  enabled={saved.enabled}
                  pending={mutationPending}
                  paramsDisabled={channelParamsDisabled}
                  nameError={nameError}
                  paramErrors={paramErrors}
                  siteAccessFields={
                    <GroupSettingsSiteAccessSection
                      groupId={groupId}
                      providerUrlInvalid={providerUrlInvalid}
                      renderSummary={() => null}

                      showProvider={false}
                      showStatus={false}
                      saved={saved}
                      draft={draft}
                      access={query.data?.site_access ?? saved.site_access}

                      forceConfirmation={forceSiteRootConfirmation}
                      disabled={mutationPending}
                      onChange={(value) =>
                        setDraft((current) => (current ? { ...current, ...value } : current))
                      }
                    />
                  }
                  onParamChange={updateParam}
                  onChannelSelect={selectChannel}
                  onChannelsRetry={() => void channelsQuery.refetch()}
                  onNameChange={(value) =>
                    setDraft((current) => (current ? { ...current, name: value } : current))
                  }

                  onSetEnabled={(value) => void setGroupEnabled(value)}
                />
              </div>
            </Dialog>
          )}
          {!unified && (
            <GroupSettingsSaveBar
              groupId={groupId}
              groupName={saved.name}
              dirty={dirty}
              pending={pending}
              blocked={mutationPending}
              error={error}
              savedFeedback={savedFeedback}
              valid={valid}
              deletePending={deletePending}
              deleted={deleted}
              onDeletePendingChange={setDeletePending}
              onDeleted={onDeleted}
              onDiscard={discard}
              onSave={requestSave}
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
    gap: 0,
    minWidth: 0,
    paddingTop: 0,
  },
  refreshing: {
    display: 'flex',
    justifyContent: 'flex-end',
    color: 'var(--color-text-faint)',
    paddingBottom: 'var(--space-2)',
  },
  skeleton: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
  layout: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    alignItems: 'start',
    marginTop: 0,
  },
  content: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-4)',
  },
  connectionPanel: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-4)',
    padding: 'var(--space-4)',
  },
})
