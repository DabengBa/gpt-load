import { useState } from 'react'
import type { SettingsPatch } from '@shared/control/resources/settings'
import type { ProxyDraftState } from '@shared/control/resources/proxy'
import type { SettingsDraftController } from '@shared/controllers/settings-draft'

export function useSettingsActions(options: {
  controller: SettingsDraftController
  proxyState: ProxyDraftState
  dirty: boolean
  operationLocked: boolean
  resetEditors: () => void
  resetProxy: () => void
}) {
  const [discardDialogOpen, setDiscardDialogOpen] = useState(false)
  const requestDiscard = (): void => {
    if (!options.dirty || options.operationLocked) return
    setDiscardDialogOpen(true)
  }
  const confirmDiscard = (): void => {
    options.controller.discard()
    options.resetEditors()
    options.resetProxy()
    setDiscardDialogOpen(false)
  }
  const handleSaveAll = async (): Promise<void> => {
    const extra: SettingsPatch =
      options.proxyState.dirty && options.proxyState.value !== undefined
        ? { proxy_config: options.proxyState.value }
        : {}
    await options.controller.saveAll(extra)
  }
  return { discardDialogOpen, setDiscardDialogOpen, requestDiscard, confirmDiscard, handleSaveAll }
}
