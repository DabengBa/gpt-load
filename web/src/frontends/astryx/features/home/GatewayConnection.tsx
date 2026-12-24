import type { HomeBaseDto } from '@shared/control/resources/home'
import type { GatewayClientID } from '@shared/domain/home/gateway-clients'

import { useGatewayConnectionModel } from './parts/gatewayConnectionModel'
import { GatewayConnectionView } from './parts/gatewayConnectionView'

export function GatewayConnection({
  accessKeys,
  selectedAccessKeyID,
  clientID,
  credential,
  selfScoped = false,
  onAccessKeyChange,
  onClientChange,
}: {
  accessKeys: HomeBaseDto['access_keys']
  selectedAccessKeyID: number | null
  clientID: GatewayClientID
  credential?: string
  selfScoped?: boolean
  onAccessKeyChange: (id: number) => void
  onClientChange: (id: GatewayClientID) => void
}) {
  const model = useGatewayConnectionModel({
    accessKeys,
    selectedAccessKeyID,
    clientID,
    credential,
    selfScoped,
    onAccessKeyChange,
    onClientChange,
  })
  const {
    t,
    controller,
    actions,
    copyFallbackDialog,
    selectedKey,
    selectOptions,
    selectedProtocolSet,
    currentClient,
    currentRequiredProtocol,
    ccSwitchTargetID,
    ccSwitchModel,
    setCcSwitchModel,
    tightViewport,
    selectedKeySupportsClient,
    quickImportAvailable,
    quickImportRequiresModel,
    quickImportReady,
    maskedSnippet,
    clientFieldList,
    clientLabel,
    selectedClientKind,
    quickImportClientLabel,
    configurationLanguage,
    copyConfigurationLabel,
    visibleFeedback,
    feedbackMessage,
    copySucceeded,
    selectKey,
    selectCCSwitchTarget,
    copyAccessKey,
    copyClientConfiguration,
    copyField,
    openQuickImport,
  } = model
  const actionBusy = actions.busy
  const confirmOpen = actions.confirmOpen

  return (
    <GatewayConnectionView
      t={t}
      selectedAccessKeyID={selectedAccessKeyID}
      selfScoped={selfScoped}
      clientID={clientID}
      selectedKey={selectedKey}
      selectOptions={selectOptions}
      selectedProtocolSet={selectedProtocolSet}
      currentClient={currentClient}
      currentRequiredProtocol={currentRequiredProtocol}
      ccSwitchTargetID={ccSwitchTargetID}
      ccSwitchModel={ccSwitchModel}
      tightViewport={tightViewport}
      selectedKeySupportsClient={selectedKeySupportsClient}
      quickImportAvailable={quickImportAvailable}
      quickImportRequiresModel={quickImportRequiresModel}
      quickImportReady={quickImportReady}
      maskedSnippet={maskedSnippet}
      clientFieldList={clientFieldList}
      clientLabel={clientLabel}
      selectedClientKind={selectedClientKind}
      quickImportClientLabel={quickImportClientLabel}
      configurationLanguage={configurationLanguage}
      copyConfigurationLabel={copyConfigurationLabel}
      visibleFeedback={visibleFeedback}
      feedbackMessage={feedbackMessage}
      copySucceeded={copySucceeded}
      actionBusy={actionBusy}
      confirmOpen={confirmOpen}
      copyFallbackDialog={copyFallbackDialog}
      onSelectKey={selectKey}
      onClientChange={onClientChange}
      onCopyKey={() => void copyAccessKey()}
      onSelectCCSwitchTarget={selectCCSwitchTarget}
      onCcSwitchModelChange={setCcSwitchModel}
      onCopyConfiguration={() => void copyClientConfiguration()}
      onCopyField={(field) => void copyField(field)}
      onConfirmOpenChange={(open) => controller.setConfirmOpen(open)}
      onQuickImport={() => void openQuickImport()}
    />
  )
}
