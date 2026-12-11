import { useEffect, useEffectEvent, useRef } from 'react'

import { useNewGroupImportRenderSync } from './useNewGroupImportRenderSync'
import type { useNewGroupImportState, useNewGroupImportFields } from './useNewGroupImportState'
import type {
  newGroupDiscoveryReset,
  newGroupImportDiscoveryActions,
  useNewGroupImportNavigation,
  newGroupConnectionMapping,
} from './newGroupImportEditing'
import type {
  useNewGroupDiscoveryRefs,
  newGroupImportPresentation,
  useNewGroupImportOperationStatus,
} from './newGroupImportPresentation'

type ImportEffects = Pick<
  ReturnType<typeof useNewGroupImportState>,
  'draft' | 'setErrorKey' | 'setDraft' | 'setCredentialValidation'
> &
  Pick<ReturnType<typeof newGroupDiscoveryReset>, 'invalidateDiscovery' | 'cancelDiscovery'> &
  Pick<ReturnType<typeof useNewGroupDiscoveryRefs>, 'discoveryRefs'> &
  Pick<
    ReturnType<typeof useNewGroupImportFields>,
    | 'discoveryDrawerOpen'
    | 'discoveryLoading'
    | 'allChannelsStable'
    | 'shouldApplyDefaultChannel'
    | 'setShouldApplyDefaultChannel'
    | 'baselineJson'
    | 'setBaselineJson'
    | 'selectedChannel'
    | 'setConnectionParsedSuccess'
    | 'autoFilledSkip'
    | 'setAutoFilledSkip'
  > &
  Pick<ReturnType<typeof newGroupImportDiscoveryActions>, 'startDiscovery'> &
  Pick<ReturnType<typeof useNewGroupImportNavigation>, 'setPanel'> &
  Pick<ReturnType<typeof newGroupImportPresentation>, 'canDiscover'> &
  Pick<ReturnType<typeof useNewGroupImportOperationStatus>, 'payloadLocked'> &
  Pick<ReturnType<typeof newGroupConnectionMapping>, 'applyConnectionMapping'>

function useDiscoveryInvalidationWatch(args: ImportEffects) {
  const {
    draft,
    invalidateDiscovery,
    discoveryRefs: { rediscoverBaseURL: rediscoverBaseURLRef },
    discoveryDrawerOpen,
    startDiscovery,
    setPanel,
  } = args
  // Classic watch([channel_id, params, credentials, proxy])
  // → invalidateDiscovery. Effect keyed on the composite signature; the
  // credential-mapping render adjustment converges first.
  const discoveryInvalidationSignature = [
    draft.channel_id,
    JSON.stringify(draft.params),
    draft.credentials,
    JSON.stringify(draft.proxy),
  ].join('')
  const lastInvalidationSignatureRef = useRef(discoveryInvalidationSignature)
  useEffect(() => {
    if (lastInvalidationSignatureRef.current === discoveryInvalidationSignature) return
    lastInvalidationSignatureRef.current = discoveryInvalidationSignature
    invalidateDiscovery()
    const resend = rediscoverBaseURLRef.current
    rediscoverBaseURLRef.current = null
    if (resend !== null && resend === draft.params.base_url) {
      if (discoveryDrawerOpen) queueMicrotask(startDiscovery)
      else setPanel('discovery')
    }
  }, [
    discoveryInvalidationSignature,
    invalidateDiscovery,
    rediscoverBaseURLRef,
    discoveryDrawerOpen,
    startDiscovery,
    setPanel,
    draft.params.base_url,
  ])
}

function useDraftErrorClearWatch(args: ImportEffects) {
  const { draft, setErrorKey } = args
  // Classic watch(draft JSON) → clear errorKey on any draft mutation.
  const draftJson = JSON.stringify(draft)
  const lastDraftJsonRef = useRef(draftJson)
  useEffect(() => {
    if (lastDraftJsonRef.current === draftJson) return
    lastDraftJsonRef.current = draftJson
    setErrorKey('')
  }, [draftJson, setErrorKey])
}

function useDiscoveryDrawerSyncWatch(args: ImportEffects) {
  const {
    discoveryRefs: { panelRun: panelRunRef },
    discoveryDrawerOpen,
    canDiscover,
    discoveryLoading,
    cancelDiscovery,
    startDiscovery,
  } = args
  // Classic watch([discoveryDrawerOpen, canDiscover]): opening the drawer
  // auto-runs discovery once; closing cancels in-flight work. Deferred to a
  // microtask — route close is external state, so the setState lands in a
  // callback rather than the effect body.
  const syncDiscoveryDrawer = useEffectEvent(
    (open: boolean, discoverable: boolean, loading: boolean) => {
      if (!open) {
        panelRunRef.current = false
        if (loading) queueMicrotask(cancelDiscovery)
        return
      }
      if (!discoverable || panelRunRef.current) return
      panelRunRef.current = true
      queueMicrotask(startDiscovery)
    },
  )
  useEffect(() => {
    syncDiscoveryDrawer(discoveryDrawerOpen, canDiscover, discoveryLoading)
  }, [discoveryDrawerOpen, canDiscover, discoveryLoading])
}

export function useNewGroupImportEffects(args: ImportEffects) {
  useDiscoveryInvalidationWatch(args)

  useNewGroupImportRenderSync(args)

  useDraftErrorClearWatch(args)

  useDiscoveryDrawerSyncWatch(args)

  const {
    discoveryRefs: { controller: controllerRef, requestIdentity: requestIdentityRef },
  } = args
  // Unmount cleanup: abort the in-flight request; state cleanup is moot once
  // the component is gone.
  useEffect(
    () => () => {
      requestIdentityRef.current += 1
      controllerRef.current?.abort()
    },
    [controllerRef, requestIdentityRef],
  )
}
