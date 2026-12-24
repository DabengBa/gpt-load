import { useEffect, useRef, useState } from 'react'
import type { GroupSettingsDto, ProxyConfigInput } from '@shared/control/types'
import type { ChannelDto } from '@shared/control/resources/channels'
import {
  discoverModels,
  type ModelDiscoveryBaseURLSuggestion,
  type ModelDiscoveryRequest,
} from '@shared/control/resources/groups'
import type { GroupSettingsDraft } from '@shared/domain/groups/settings/group-settings-patch'
import type { ApiClient } from '@shared/http/client'
import { RequestCancelledError } from '@shared/http/errors'
import {
  expectsVersionedModelListPath,
  hasUpstreamBaseURLVersionMismatch,
  isValidUpstreamBaseURL,
  previewModelListRequestURL,
} from '@shared/lib/upstream-base-url'
import type { useT } from '../../../app/i18n'
import type { useGroupProxyDraft } from './use-group-settings-overrides'

interface BaseURLTestContext {
  apiClient: ApiClient
  identityRef: { current: number }
  controllerRef: { current: AbortController | undefined }
  setSuggestion: (suggestion: ModelDiscoveryBaseURLSuggestion | null) => void
  setResult: (result: 'success' | 'error' | null) => void
  setPending: (pending: boolean) => void
}

async function runBaseURLTest(
  ctx: BaseURLTestContext,
  request: ModelDiscoveryRequest,
  controller: AbortController,
  identity: number,
): Promise<void> {
  const { apiClient, identityRef, controllerRef } = ctx
  try {
    const result = await discoverModels(apiClient, request, controller.signal)
    if (
      identityRef.current !== identity ||
      controllerRef.current !== controller ||
      controller.signal.aborted
    ) {
      return
    }
    ctx.setSuggestion(result.base_url_suggestion ?? null)
    if (!result.base_url_suggestion) ctx.setResult('success')
  } catch (cause: unknown) {
    if (
      cause instanceof RequestCancelledError ||
      identityRef.current !== identity ||
      controllerRef.current !== controller ||
      controller.signal.aborted
    ) {
      return
    }
    ctx.setResult('error')
  } finally {
    if (
      identityRef.current === identity &&
      controllerRef.current === controller &&
      !controller.signal.aborted
    ) {
      controllerRef.current = undefined
      ctx.setPending(false)
    }
  }
}

interface BaseURLTestInputs {
  draft: GroupSettingsDraft | undefined
  saved: GroupSettingsDto | undefined
  selectedChannel: ChannelDto | undefined
  proxyState: ReturnType<typeof useGroupProxyDraft>['proxyState']
  proxyPendingRestore: boolean
  proxySupported: boolean
  t: ReturnType<typeof useT>
}

/** Pure derived connection-test presentation state, extracted from the hook so
 * the URL/version/proxy branches stay independently readable. */
function deriveBaseURLTestPresentation({
  draft,
  saved,
  selectedChannel,
  proxyState,
  proxyPendingRestore,
  proxySupported,
  t,
}: BaseURLTestInputs) {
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

  return {
    effectiveChannelId,
    baseURLPreview,
    baseURLVersionWarning,
    baseURLTestProxy,
    baseURLTestHint,
    baseURLMigrationWarning,
  }
}

export function useGroupConnectionTest({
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
}: {
  apiClient: ApiClient
  t: ReturnType<typeof useT>
  groupId: number
  saved: GroupSettingsDto | undefined
  draft: GroupSettingsDraft | undefined
  selectedChannel: ChannelDto | undefined
  proxyState: ReturnType<typeof useGroupProxyDraft>['proxyState']
  proxyPendingRestore: boolean
  proxySupported: boolean
  mutationPending: boolean
}) {
  const [testCredential, setTestCredential] = useState('')
  const [temporaryKeyOpen, setTemporaryKeyOpen] = useState(false)
  const [baseURLTestPending, setBaseURLTestPending] = useState(false)
  const [baseURLTestResult, setBaseURLTestResult] = useState<'success' | 'error' | null>(null)
  const [baseURLSuggestion, setBaseURLSuggestion] =
    useState<ModelDiscoveryBaseURLSuggestion | null>(null)
  const baseURLTestControllerRef = useRef<AbortController | undefined>(undefined)
  const baseURLTestIdentityRef = useRef(0)
  const {
    effectiveChannelId,
    baseURLPreview,
    baseURLVersionWarning,
    baseURLTestProxy,
    baseURLTestHint,
    baseURLMigrationWarning,
  } = deriveBaseURLTestPresentation({
    draft,
    saved,
    selectedChannel,
    proxyState,
    proxyPendingRestore,
    proxySupported,
    t,
  })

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
    void runBaseURLTest(
      {
        apiClient,
        identityRef: baseURLTestIdentityRef,
        controllerRef: baseURLTestControllerRef,
        setSuggestion: setBaseURLSuggestion,
        setResult: setBaseURLTestResult,
        setPending: setBaseURLTestPending,
      },
      request,
      controller,
      identity,
    )
  }

  const baseURLTestSignature = JSON.stringify({
    groupId,
    channelId: effectiveChannelId,
    params: draft?.params ?? {},
    proxy: baseURLTestProxy ?? null,
  })
  const previousBaseURLTestSignatureRef = useRef(baseURLTestSignature)
  const [lastRenderedSignature, setLastRenderedSignature] = useState(baseURLTestSignature)
  if (lastRenderedSignature !== baseURLTestSignature) {
    // Render-time adjustment: the visible test state is reset as soon as the
    // request inputs change.
    setLastRenderedSignature(baseURLTestSignature)
    setBaseURLTestPending(false)
    setBaseURLTestResult(null)
    setBaseURLSuggestion(null)
  }
  useEffect(() => {
    if (previousBaseURLTestSignatureRef.current !== baseURLTestSignature) {
      previousBaseURLTestSignatureRef.current = baseURLTestSignature
      // Only the async abort/identity bump is a passive side effect; the
      // visible state resets above happen during the adjustment render.
      baseURLTestControllerRef.current?.abort()
      baseURLTestControllerRef.current = undefined
      baseURLTestIdentityRef.current++
    }
  }, [baseURLTestSignature])

  useEffect(() => () => baseURLTestControllerRef.current?.abort(), [])

  function resetResult() {
    setTestCredential('')
    setBaseURLTestResult(null)
    setBaseURLSuggestion(null)
  }

  function onTemporaryKeyOpenChange(open: boolean) {
    setTemporaryKeyOpen(open)
    if (!open) setTestCredential('')
  }

  return {
    form: {
      baseURLPreview:
        baseURLPreview === null
          ? t('group.settings.baseURLHint.requestPending')
          : t('group.settings.baseURLHint.request', { url: baseURLPreview }),
      baseURLVersionWarning,
      baseURLMigrationWarning,
      baseURLSuggestion,
      baseURLTestPending,
      baseURLTestResult,
      baseURLTestHint,
      temporaryKeyOpen,
      onTemporaryKeyOpenChange,
      temporaryCredential: testCredential,
      onTemporaryCredentialChange: setTestCredential,
      onTestBaseURL: () => startBaseURLTest(),
      onTestBaseURLWithTemporaryKey: () => {
        if (testCredential.trim()) startBaseURLTest(testCredential)
      },
    },
    closeTemporaryKey: () => onTemporaryKeyOpenChange(false),
    invalidateBaseURLTest,
    resetResult,
  }
}
