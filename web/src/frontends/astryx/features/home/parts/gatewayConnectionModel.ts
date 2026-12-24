import { useCallback, useState, useSyncExternalStore } from 'react'
import { revealAccessKey } from '@shared/control/resources/access-keys'
import type { HomeBaseDto } from '@shared/control/resources/home'
import { createGatewayActionsController } from '@shared/controllers/gateway-actions'
import type { CCSwitchTargetID, GatewayClientID } from '@shared/domain/home/gateway-clients'
import { ccSwitchTargets, clientQuickImportURL } from '@shared/domain/home/gateway-clients'
import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { useClipboardCopy } from '../../../app/use-clipboard-copy'
import { deriveGatewayValues } from './gatewayConnectionDerived'
import { useGatewaySyncEffects } from './gatewayConnectionSync'
import { useMediaQuery } from '../../../app/use-media-query'
import { buildAndCopyConfiguration, copyCodexConfiguration } from '../gatewayConnectionActions'

export function useGatewayConnectionModel(props: {
  accessKeys: HomeBaseDto['access_keys']
  selectedAccessKeyID: number | null
  clientID: GatewayClientID
  credential?: string
  selfScoped: boolean
  onAccessKeyChange: (id: number) => void
  onClientChange: (id: GatewayClientID) => void
}) {
  const { accessKeys, selectedAccessKeyID, clientID, credential, selfScoped } = props
  const { apiClient } = useAppServices()
  const t = useT()
  const { copy, reset: resetCopy, dialog: copyFallbackDialog } = useClipboardCopy()
  const [controller] = useState(() => createGatewayActionsController())
  const actions = useSyncExternalStore(
    useCallback((listener) => controller.subscribe(listener), [controller]),
    () => controller.getSnapshot(),
  )
  const [ccSwitchTargetID, setCcSwitchTargetID] = useState<CCSwitchTargetID>('claude')
  const [ccSwitchModel, setCcSwitchModel] = useState('')
  const tightViewport = useMediaQuery('(max-width: 560px)')
  const origin = useState(() => window.location.origin)[0]
  const derived = deriveGatewayValues({
    accessKeys,
    selectedAccessKeyID,
    clientID,
    ccSwitchTargetID,
    ccSwitchModel,
    origin,
    feedback: actions.feedback,
    t,
  })
  const {
    selectedKey,
    selectedProtocolSet,
    quickImportReady,
    maskedSnippet,
    clientFieldList,
    selectedKeySupportsClient,
  } = derived
  useGatewaySyncEffects({
    controller,
    accessKeys,
    selectedAccessKeyID,
    selectedAccessKeyPresent: selectedKey !== null,
    clientID,
    credential,
    selfScoped,
    selectedProtocols: selectedKey?.protocols ?? [],
    ccSwitchTargetID,
    ccSwitchModel,
    setCcSwitchModel,
    setCcSwitchTargetID,
    resetCopy,
    reveal: (accessKeyID, signal) =>
      revealAccessKey(apiClient, accessKeyID, signal).then((result) => result.key),
  })
  function selectKey(value: string): void {
    if (actions.busy) return
    const id = Number(value)
    if (Number.isSafeInteger(id) && accessKeys.some((item) => item.id === id))
      props.onAccessKeyChange(id)
  }
  function selectCCSwitchTarget(value: CCSwitchTargetID): void {
    if (actions.busy) return
    const target = ccSwitchTargets.find((item) => item.id === value)
    if (!target || !selectedProtocolSet.has(target.requiredProtocol)) return
    controller.invalidate()
    controller.setConfirmOpen(false)
    setCcSwitchTargetID(target.id)
  }
  async function copyAccessKey(): Promise<void> {
    await controller.withRevealedKey('key', async (key, isCurrent) => {
      if (!isCurrent()) return
      return copy(key)
    })
  }
  async function copyClientConfiguration(): Promise<void> {
    if (!selectedKeySupportsClient) return
    if (clientID === 'codex') {
      await copyCodexConfiguration(copy, controller, maskedSnippet)
      return
    }
    await controller.withRevealedKey('configuration', (key, isCurrent) =>
      buildAndCopyConfiguration(
        copy,
        clientID,
        origin,
        key,
        ccSwitchTargetID,
        ccSwitchModel,
        selectedKey?.name ?? '',
        isCurrent,
      ),
    )
  }
  async function copyField(field: { id: 'baseUrl' | 'apiKey'; secret?: boolean }): Promise<void> {
    if (!selectedKeySupportsClient) return
    if (!field.secret) {
      const entry = clientFieldList.find((item) => item.id === field.id)
      if (!entry) return
      try {
        const result = await copy(entry.value)
        if (result === 'success') controller.reportImmediate(field.id, 'success')
      } catch {
        controller.reportImmediate(field.id, 'failure')
      }
      return
    }
    await controller.withRevealedKey(field.id, async (key, isCurrent) => {
      if (!isCurrent()) return
      return copy(key)
    })
  }
  async function openQuickImport(): Promise<void> {
    if (!quickImportReady || actions.busy) return
    const popup = window.open('about:blank', '_blank')
    if (!popup) {
      controller.reportImmediate('quick-import', 'popup-blocked')
      return
    }
    try {
      popup.opener = null
    } catch {
      popup.close()
      controller.reportImmediate('quick-import', 'failure')
      return
    }
    controller.setConfirmOpen(false)
    let target: string | undefined
    const opened = await controller.withRevealedKey('quick-import', (key, isCurrent) => {
      if (!isCurrent()) return
      target =
        clientQuickImportURL(
          clientID,
          origin,
          key,
          ccSwitchTargetID,
          ccSwitchModel,
          selectedKey?.name ?? '',
        ) ?? undefined
      if (!target) throw new Error('QUICK_IMPORT_UNAVAILABLE')
      if (!isCurrent()) return
      popup.location.replace(target)
    })
    target = undefined
    if (!opened) popup.close()
  }

  return {
    t,
    controller,
    actions,
    copyFallbackDialog,
    ...derived,
    ccSwitchTargetID,
    ccSwitchModel,
    setCcSwitchModel,
    tightViewport,
    selectKey,
    selectCCSwitchTarget,
    copyAccessKey,
    copyClientConfiguration,
    copyField,
    openQuickImport,
  }
}
