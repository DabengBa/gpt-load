import { type ChannelDto } from '@shared/control/resources/channels'
import type { ModelCandidate } from '@shared/control/resources/providers'
import { isValidUpstreamBaseURL } from '@shared/lib/upstream-base-url'

import { type ModelDraftItem } from '@shared/domain/import/model-draft'

import { mapConnectionToChannel, parseConnectionJSON } from '@shared/domain/import/connection-json'
import { initialChannelParams } from './newGroupImportDraft'
import {
  appendDiscoveredModels,
  buildDiscoveryRequest,
  runDiscoveryRequest,
  updateModelRows,
} from './newGroupImportDiscovery'
import { useNewGroupImportRoute } from './useNewGroupImportRoute'
import type {
  useNewGroupDiscoveryRefs,
  useNewGroupImportOperationStatus,
  newGroupImportPresentation,
} from './newGroupImportPresentation'
import type { useNewGroupImportFields, useNewGroupImportState } from './useNewGroupImportState'

export function newGroupDiscoveryReset({
  discoveryRefs,
  setDiscoveryLoading,
  setDiscoveryCandidates,
  setDiscoveryErrorKey,
  setDiscoveryBaseURLSuggestion,
}: Pick<ReturnType<typeof useNewGroupDiscoveryRefs>, 'discoveryRefs'> &
  Pick<
    ReturnType<typeof useNewGroupImportFields>,
    | 'setDiscoveryLoading'
    | 'setDiscoveryCandidates'
    | 'setDiscoveryErrorKey'
    | 'setDiscoveryBaseURLSuggestion'
  >) {
  function cancelDiscovery(): void {
    discoveryRefs.requestIdentity.current += 1
    discoveryRefs.controller.current?.abort()
    discoveryRefs.controller.current = undefined
    setDiscoveryLoading(false)
  }

  function invalidateDiscovery(): void {
    cancelDiscovery()
    setDiscoveryCandidates([])
    setDiscoveryErrorKey('')
    setDiscoveryBaseURLSuggestion(null)
  }

  return { cancelDiscovery, invalidateDiscovery }
}

export function useNewGroupImportNavigation({
  routeState,
}: Pick<ReturnType<typeof useNewGroupImportState>, 'routeState'>) {
  const { setPanel, setModelSearch, setDiscoverySearch, setDiscoveryFilter } =
    useNewGroupImportRoute(routeState)
  return { setPanel, setModelSearch, setDiscoverySearch, setDiscoveryFilter }
}

export function newGroupImportFieldActions({
  setShouldApplyDefaultChannel,
  setParamTouched,
  payloadLocked,
  setSelectedChannelCache,
  selectedChannel,
  draft,
  setDraft,
  setPanel,
  setConnectionParsedSuccess,
  nextModelKeyRef,
  setServerModelConflicts,
  modelEditorRef,
  setRevealAllModelErrors,
}: Pick<
  ReturnType<typeof useNewGroupImportFields>,
  | 'setShouldApplyDefaultChannel'
  | 'setParamTouched'
  | 'setSelectedChannelCache'
  | 'selectedChannel'
  | 'setConnectionParsedSuccess'
  | 'nextModelKeyRef'
  | 'setServerModelConflicts'
  | 'modelEditorRef'
  | 'setRevealAllModelErrors'
> &
  Pick<ReturnType<typeof useNewGroupImportOperationStatus>, 'payloadLocked'> &
  Pick<ReturnType<typeof useNewGroupImportState>, 'draft' | 'setDraft'> &
  Pick<ReturnType<typeof useNewGroupImportNavigation>, 'setPanel'>) {
  function cancelDefaultChannel(): void {
    setShouldApplyDefaultChannel(false)
  }

  function resetParamTouches(): void {
    setParamTouched({})
  }

  function touchChannelParam(key: string): void {
    setParamTouched((current) => (current[key] ? current : { ...current, [key]: true }))
  }

  function selectChannel(channel: ChannelDto): void {
    if (payloadLocked) return
    cancelDefaultChannel()
    resetParamTouches()
    setSelectedChannelCache(channel)
    const importedBaseURL = selectedChannel === null ? draft.params.base_url?.trim() : undefined
    const urlField = channel.param_fields.find((field) => field.input_kind === 'url')
    setDraft((current) => ({
      ...current,
      channel_id: channel.channel_id,
      params: {
        ...initialChannelParams(channel),
        ...(importedBaseURL && urlField ? { [urlField.key]: importedBaseURL } : {}),
      },
    }))

    setPanel(undefined)
  }

  function setChannelParam(key: string, value: string): void {
    cancelDefaultChannel()
    setConnectionParsedSuccess(false)
    setDraft((current) => {
      const params = { ...current.params }
      if (key === 'base_url' && !value.trim()) delete params.base_url
      else params[key] = value
      return { ...current, params }
    })
  }

  function createManualRow(): ModelDraftItem {
    const key = nextModelKeyRef.current++
    return {
      id: '',
      name: '',
      sources: [],
      pricing_status: 'pending',
      alias: '',
      alias_enabled: false,
      editable_id: true,
      key,
    }
  }

  function updateModels(models: ModelDraftItem[]): void {
    setServerModelConflicts([])
    setDraft((current) => updateModelRows(current, models))
  }

  async function addManualModel(): Promise<void> {
    if (payloadLocked) return
    if (draft.models.length === 0) {
      updateModels([createManualRow()])
      return
    }
    await modelEditorRef.current?.addManual()
  }

  async function focusFirstInvalidModel(): Promise<void> {
    setRevealAllModelErrors(true)
    await modelEditorRef.current?.focusFirstInvalid()
  }

  return {
    selectChannel,
    setChannelParam,
    touchChannelParam,
    createManualRow,
    updateModels,
    addManualModel,
    focusFirstInvalidModel,
  }
}

export function newGroupConnectionMapping({
  setConnectionParsedSuccess,
  setConnectionUnsupported,
  selectedChannel,
  draft,
  setAutoFilledSkip,
  setChannelParam,
  touchChannelParam,
  setDraft,
  connectionUnsupported,
  connectionMappingBlocked,
}: Pick<
  ReturnType<typeof useNewGroupImportFields>,
  | 'setConnectionParsedSuccess'
  | 'setConnectionUnsupported'
  | 'selectedChannel'
  | 'setAutoFilledSkip'
  | 'connectionUnsupported'
> &
  Pick<ReturnType<typeof useNewGroupImportState>, 'draft' | 'setDraft'> &
  Pick<ReturnType<typeof newGroupImportFieldActions>, 'setChannelParam' | 'touchChannelParam'> &
  Pick<ReturnType<typeof newGroupImportPresentation>, 'connectionMappingBlocked'>) {
  // 将连接 JSON 按当前渠道 schema 映射到既有字段。无法完整映射时保留用户可见
  // 原输入并阻断 discover/create，避免原始 JSON 越过请求边界。
  function applyConnectionMapping(): void {
    setConnectionParsedSuccess(false)
    setConnectionUnsupported(false)

    const channel = selectedChannel
    if (!channel) return

    const parsed = parseConnectionJSON(draft.credentials)
    if (!parsed) return

    const mapping = mapConnectionToChannel(parsed, channel)
    if (mapping.credentials === null || mapping.urlParamKey === null) {
      // 无法同时映射 URL 与 api_key：保留原输入，阻断请求边界。
      setConnectionUnsupported(true)
      return
    }

    setAutoFilledSkip(true)
    if (mapping.urlParamKey !== null) {
      setChannelParam(mapping.urlParamKey, parsed.baseURL)
      touchChannelParam(mapping.urlParamKey)
    }
    setDraft((current) => ({ ...current, credentials: mapping.credentials ?? '' }))
    // 非法 URL 继续交给既有字段错误展示，不显示"已自动填入"的成功提示。
    setConnectionParsedSuccess(isValidUpstreamBaseURL(parsed.baseURL))
  }

  function ensureConnectionMapping(): boolean {
    const parsed = parseConnectionJSON(draft.credentials)
    if (!parsed) {
      setConnectionUnsupported(false)
      return true
    }

    const channel = selectedChannel
    if (!channel) {
      setConnectionUnsupported(true)
      return false
    }

    // 请求构造前同步重试一次，覆盖 schema resolve 与 watcher 尚未收敛的窗口。
    applyConnectionMapping()
    return !connectionUnsupported && !connectionMappingBlocked
  }
  return { applyConnectionMapping, ensureConnectionMapping }
}

export function newGroupImportDiscoveryActions({
  ensureConnectionMapping,
  canDiscover,
  discoveryDrawerOpen,
  setPanel,
  discoveryRefs,
  payloadLocked,
  setChannelParam,
  setDiscoveryBaseURLSuggestion,
  discoveryLoading,
  draft,
  draftProxyOverride,
  cancelDiscovery,
  setDiscoveryCandidates,
  setDiscoveryErrorKey,
  setDiscoveryLoading,
  setDraft,
  setServerModelConflicts,
  nextModelKeyRef,
  apiClient,
}: Pick<ReturnType<typeof newGroupConnectionMapping>, 'ensureConnectionMapping'> &
  Pick<ReturnType<typeof newGroupImportPresentation>, 'canDiscover' | 'draftProxyOverride'> &
  Pick<
    ReturnType<typeof useNewGroupImportFields>,
    | 'discoveryDrawerOpen'
    | 'setDiscoveryBaseURLSuggestion'
    | 'discoveryLoading'
    | 'setDiscoveryCandidates'
    | 'setDiscoveryErrorKey'
    | 'setDiscoveryLoading'
    | 'setServerModelConflicts'
    | 'nextModelKeyRef'
  > &
  Pick<ReturnType<typeof useNewGroupImportNavigation>, 'setPanel'> &
  Pick<ReturnType<typeof useNewGroupDiscoveryRefs>, 'discoveryRefs'> &
  Pick<ReturnType<typeof useNewGroupImportOperationStatus>, 'payloadLocked'> &
  Pick<ReturnType<typeof newGroupImportFieldActions>, 'setChannelParam'> &
  Pick<ReturnType<typeof useNewGroupImportState>, 'draft' | 'setDraft' | 'apiClient'> &
  Pick<ReturnType<typeof newGroupDiscoveryReset>, 'cancelDiscovery'>) {
  function requestDiscovery(): void {
    if (!ensureConnectionMapping() || !canDiscover) return
    if (!discoveryDrawerOpen) {
      setPanel('discovery')
      return
    }
    discoveryRefs.panelRun.current = true
    startDiscovery()
  }

  /**
   * Applies a discovered base URL to the draft only. Nothing is persisted here:
   * the draft change invalidates the result and starts a fresh discovery.
   */
  function applyBaseURLSuggestion(baseURL: string): void {
    if (payloadLocked) return
    discoveryRefs.rediscoverBaseURL.current = baseURL
    setChannelParam('base_url', baseURL)
    setDiscoveryBaseURLSuggestion(null)
  }

  function startDiscovery(): void {
    if (!ensureConnectionMapping() || !canDiscover || discoveryLoading) return
    const request = buildDiscoveryRequest(draft, draftProxyOverride)
    cancelDiscovery()
    const controller = new AbortController()
    discoveryRefs.controller.current = controller
    const identity = ++discoveryRefs.requestIdentity.current
    setDiscoveryCandidates([])
    setDiscoveryErrorKey('')
    setDiscoveryBaseURLSuggestion(null)
    setDiscoveryLoading(true)
    void runDiscoveryRequest({
      apiClient,
      request,
      controller,
      identity,
      refs: discoveryRefs,
      isCurrent: (currentIdentity, currentController) =>
        discoveryRefs.requestIdentity.current === currentIdentity &&
        discoveryRefs.controller.current === currentController,
      onSuccess: (result) => {
        setDiscoveryCandidates(result.models)
        setDiscoveryBaseURLSuggestion(result.base_url_suggestion ?? null)
      },
      onFinished: () => setDiscoveryLoading(false),
      onError: () => setDiscoveryErrorKey('common.modelDiscoveryFailed'),
      onDraftModels: (updater) => setDraft(updater),
    })
  }

  function confirmCandidates(selectedCandidates: ModelCandidate[]): void {
    setServerModelConflicts([])
    setDraft((current) =>
      appendDiscoveredModels(current, selectedCandidates, () => nextModelKeyRef.current++),
    )
    setPanel(undefined)
  }

  return { requestDiscovery, applyBaseURLSuggestion, startDiscovery, confirmCandidates }
}
