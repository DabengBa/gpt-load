import { useEffect, useRef, useState } from 'react'
import { registerEphemeralStateCleaner } from '@shared/controllers/ephemeral-state'
import type { createGatewayActionsController } from '@shared/controllers/gateway-actions'
import {
  ccSwitchTargets,
  type CCSwitchTargetID,
  type GatewayClientID,
} from '@shared/domain/home/gateway-clients'

type Controller = ReturnType<typeof createGatewayActionsController>
export interface GatewaySyncInput {
  controller: Controller
  accessKeys: readonly { id: number }[]
  selectedAccessKeyID: number | null
  selectedAccessKeyPresent: boolean
  clientID: GatewayClientID
  credential?: string
  selfScoped: boolean
  selectedProtocols: readonly string[]
  ccSwitchTargetID: CCSwitchTargetID
  ccSwitchModel: string
  setCcSwitchModel: (value: string) => void
  setCcSwitchTargetID: (id: CCSwitchTargetID) => void
  resetCopy: () => void
  reveal: (accessKeyID: number, signal: AbortSignal) => Promise<string>
}

export function useGatewaySyncEffects(input: GatewaySyncInput): void {
  const {
    controller,
    accessKeys,
    selectedAccessKeyID,
    selectedAccessKeyPresent,
    clientID,
    credential,
    selfScoped,
    selectedProtocols,
    ccSwitchTargetID,
    ccSwitchModel,
    setCcSwitchModel,
    setCcSwitchTargetID,
    resetCopy,
    reveal,
  } = input

  useEffect(() => {
    controller.setOps({ reveal, onInvalidate: resetCopy })
  }, [controller, reveal, resetCopy])

  useEffect(() => {
    controller.setInput({
      selectedAccessKeyID,
      selectedAccessKeyPresent,
      clientID,
      selfScoped,
      credential,
    })
  }, [controller, selectedAccessKeyID, selectedAccessKeyPresent, clientID, selfScoped, credential])

  useEffect(() => {
    if (selectedAccessKeyID !== null && accessKeys.some((item) => item.id === selectedAccessKeyID))
      return
    controller.selectionLost()
  }, [controller, accessKeys, selectedAccessKeyID])

  const prevSelectionRef = useRef({ key: selectedAccessKeyID, client: clientID })
  useEffect(() => {
    const previous = prevSelectionRef.current
    prevSelectionRef.current = { key: selectedAccessKeyID, client: clientID }
    if (previous.key !== selectedAccessKeyID || previous.client !== clientID)
      controller.selectionChanged()
  }, [controller, selectedAccessKeyID, clientID])

  const [lastKeyID, setLastKeyID] = useState(selectedAccessKeyID)
  if (lastKeyID !== selectedAccessKeyID) {
    setLastKeyID(selectedAccessKeyID)
    setCcSwitchModel('')
  }

  const [lastProtocols, setLastProtocols] = useState(selectedProtocols)
  if (lastProtocols !== selectedProtocols) {
    setLastProtocols(selectedProtocols)
    const protocolSet = new Set(selectedProtocols ?? [])
    const currentTarget = ccSwitchTargets.find((item) => item.id === ccSwitchTargetID)
    if (!currentTarget || !protocolSet.has(currentTarget.requiredProtocol)) {
      const supported = ccSwitchTargets.find((item) => protocolSet.has(item.requiredProtocol))
      if (supported) setCcSwitchTargetID(supported.id)
    }
  }

  const prevConfigRef = useRef({ ccSwitchTargetID, ccSwitchModel, credential })
  useEffect(() => {
    const previous = prevConfigRef.current
    if (
      previous.ccSwitchTargetID === ccSwitchTargetID &&
      previous.ccSwitchModel === ccSwitchModel &&
      previous.credential === credential
    )
      return
    prevConfigRef.current = { ccSwitchTargetID, ccSwitchModel, credential }
    controller.invalidate()
  }, [controller, ccSwitchTargetID, ccSwitchModel, credential])

  useEffect(() => {
    const unregister = registerEphemeralStateCleaner(() => controller.invalidate())
    return () => {
      unregister()
      controller.dispose()
    }
  }, [controller])
}
