import type { HomeBaseDto } from '@shared/control/resources/home'
import type { createGatewayActionsController } from '@shared/controllers/gateway-actions'
import type { CCSwitchTargetID, GatewayClientID } from '@shared/domain/home/gateway-clients'
import {
  ccSwitchTargets,
  clientConfiguration,
  clientFields,
  clientRequiredProtocol,
  gatewayClients,
} from '@shared/domain/home/gateway-clients'
import type { MessageId } from '@shared/i18n/message-ids'
import type { useT } from '../../../app/i18n'
import { gatewayFeedbackMessage } from './gatewayFeedbackMessage'

type Feedback = ReturnType<
  ReturnType<typeof createGatewayActionsController>['getSnapshot']
>['feedback']

export interface GatewayDerivedInput {
  accessKeys: HomeBaseDto['access_keys']
  selectedAccessKeyID: number | null
  clientID: GatewayClientID
  ccSwitchTargetID: CCSwitchTargetID
  ccSwitchModel: string
  origin: string
  feedback: Feedback
  t: ReturnType<typeof useT>
}

export function deriveGatewayValues(input: GatewayDerivedInput) {
  const {
    accessKeys,
    selectedAccessKeyID,
    clientID,
    ccSwitchTargetID,
    ccSwitchModel,
    origin,
    feedback,
    t,
  } = input
  const selectedKey = accessKeys.find((item) => item.id === selectedAccessKeyID) ?? null
  const selectedProtocolSet = new Set(selectedKey?.protocols ?? [])
  const selectOptions = accessKeys.map((item) => ({
    value: String(item.id),
    label: `${item.name} · ${item.masked_key}`,
  }))
  const currentClient = gatewayClients.find((item) => item.id === clientID) ?? gatewayClients[0]!
  const currentCCSwitchTarget =
    ccSwitchTargets.find((item) => item.id === ccSwitchTargetID) ?? ccSwitchTargets[0]!
  const currentRequiredProtocol = clientRequiredProtocol(currentClient, currentCCSwitchTarget)
  const selectedKeySupportsClient = Boolean(
    !currentRequiredProtocol || selectedProtocolSet.has(currentRequiredProtocol),
  )
  const quickImportAvailable = Boolean(currentClient.quickImport)
  const quickImportRequiresModel = clientID === 'cc-switch' && currentCCSwitchTarget.requiresModel
  const quickImportReady =
    quickImportAvailable &&
    selectedKeySupportsClient &&
    (!quickImportRequiresModel || Boolean(ccSwitchModel.trim()))
  const maskedSnippet = selectedKey
    ? clientConfiguration(
        clientID,
        origin,
        selectedKey.masked_key,
        ccSwitchTargetID,
        ccSwitchModel,
        `GPT-Load · ${selectedKey.name}`,
      )
    : ''
  const clientFieldList =
    selectedKey && currentClient.configKind === 'fields'
      ? clientFields(clientID, origin, selectedKey.masked_key)
      : []

  const labels = deriveGatewayLabels(input)

  const visibleFeedback =
    feedback !== null &&
    feedback.accessKeyID === selectedAccessKeyID &&
    feedback.clientID === clientID
      ? feedback
      : null

  return {
    selectedKey,
    selectedProtocolSet,
    selectOptions,
    currentClient,
    currentRequiredProtocol,
    selectedKeySupportsClient,
    quickImportAvailable,
    quickImportRequiresModel,
    quickImportReady,
    maskedSnippet,
    clientFieldList,
    ...labels,
    visibleFeedback,
    feedbackMessage: gatewayFeedbackMessage(visibleFeedback, labels.quickImportClientLabel, t),
    copySucceeded: (
      target: import('@shared/controllers/gateway-actions').GatewayActionTarget,
    ): boolean => visibleFeedback?.target === target && visibleFeedback.kind === 'success',
  }
}

function deriveGatewayLabels({ t, clientID, ccSwitchTargetID }: GatewayDerivedInput) {
  const clientLabel = (id: GatewayClientID): string =>
    t(`home.ledger.connection.clients.${id}` as MessageId)
  const selectedClientKind = (id: GatewayClientID): string => {
    const kind = gatewayClients.find((item) => item.id === id)?.kind
    return kind ? t(`home.ledger.connection.clientKinds.${kind}` as MessageId) : ''
  }
  const quickImportClientLabel =
    clientID === 'cc-switch'
      ? `${clientLabel(clientID)} · ${t(`home.ledger.connection.ccSwitchTargets.${ccSwitchTargetID}` as MessageId)}`
      : clientLabel(clientID)
  const configurationLanguage =
    clientID === 'new-api'
      ? t('home.ledger.connection.connectionInfo')
      : clientID === 'cc-switch'
        ? t('home.ledger.connection.importParameters')
        : t('home.ledger.connection.configuration')
  const copyConfigurationLabel =
    clientID === 'new-api'
      ? t('home.ledger.connection.copyConnectionInfo')
      : clientID === 'cc-switch'
        ? t('home.ledger.connection.copyImportParameters')
        : t('home.ledger.connection.copyConfiguration')

  return {
    clientLabel,
    selectedClientKind,
    quickImportClientLabel,
    configurationLanguage,
    copyConfigurationLabel,
  }
}
