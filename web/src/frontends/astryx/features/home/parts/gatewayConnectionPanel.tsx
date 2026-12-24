import * as stylex from '@stylexjs/stylex'
import { Button, CodeBlock, Selector, Icon, VStack, Text, HStack, Stack } from '@astryxdesign/core'
import { Check, Copy, Zap } from 'lucide-react'

import { ClientPicker } from '../ClientPicker'
import type { GatewayClientID } from '@shared/domain/home/gateway-clients'
import type { MessageId } from '@shared/i18n/message-ids'
import { GatewayCcSwitch } from './gatewayCcSwitch'
import type { GatewayConnectionViewProps } from './gatewayConnectionView'
import { styles } from './gatewayConnectionStyles'

export function GatewayConnectionPanel(props: GatewayConnectionViewProps) {
  const {
    t,
    clientID,
    selectedKey,
    selectedProtocolSet,
    ccSwitchTargetID,
    ccSwitchModel,
    tightViewport,
    selectedKeySupportsClient,
    quickImportAvailable,
    quickImportRequiresModel,
    quickImportReady,
    clientLabel,
    selectedClientKind,
    quickImportClientLabel,
    currentRequiredProtocol,
    copySucceeded,
    actionBusy,
    onCopyKey,
    onSelectCCSwitchTarget,
    onCcSwitchModelChange,
  } = props
  return (
    <>
      <HStack xstyle={styles.toolbar}>
        <Stack xstyle={styles.keyField}>
          <label {...stylex.props(styles.label)} htmlFor="gateway-access-key">
            {t('home.ledger.connection.accessKey')}
          </label>
          <HStack xstyle={styles.keyControl}>
            <Selector
              id="gateway-access-key"
              variant="ghost"
              size="sm"
              controlXstyle={styles.keySelector}
              label={t('home.ledger.connection.accessKey')}
              isLabelHidden
              value={String(selectedKey?.id ?? '')}
              options={props.selectOptions}
              isDisabled={actionBusy || props.selfScoped}
              onChange={props.onSelectKey}
            />
            <Text as="span" type="inherit" xstyle={styles.keyCopy}>
              <Button
                variant="ghost"
                size="sm"
                isIconOnly
                label={t('home.ledger.connection.copyAccessKey')}
                icon={
                  copySucceeded('key') ? (
                    <Icon icon={Check} size="sm" />
                  ) : (
                    <Icon icon={Copy} size="sm" />
                  )
                }
                isLoading={actionBusy}
                isDisabled={actionBusy}
                onClick={onCopyKey}
              />
            </Text>
          </HStack>
        </Stack>
        <Stack xstyle={styles.clients}>
          <Text as="span" type="inherit" id="gateway-client-label" xstyle={styles.label}>
            {t('home.ledger.connection.clients.label')}
          </Text>
          <ClientPicker
            value={clientID}
            protocols={selectedKey?.protocols ?? []}
            disabled={actionBusy}
            onChange={props.onClientChange}
          />
        </Stack>
      </HStack>
      <Stack xstyle={styles.panel}>
        <VStack as="header" xstyle={styles.panelHeader}>
          <Text as="span" type="inherit" xstyle={styles.panelTitle}>
            <strong {...stylex.props(styles.panelTitleStrong)}>{clientLabel(clientID)}</strong>
            <Text as="span" type="inherit" xstyle={styles.panelTitleKind}>
              {selectedClientKind(clientID)}
            </Text>
          </Text>
          {quickImportAvailable && (
            <Button
              size="sm"
              icon={<Icon icon={Zap} size="sm" />}
              isDisabled={!quickImportReady || actionBusy}
              isLoading={actionBusy}
              label={t(
                clientID === 'cc-switch'
                  ? 'home.ledger.connection.importAndEnable'
                  : 'home.ledger.connection.quickImport',
              )}
              onClick={() => props.onConfirmOpenChange(true)}
            />
          )}
        </VStack>
        <Stack xstyle={styles.panelBody}>
          {clientID === 'cc-switch' && (
            <GatewayCcSwitch
              t={t}
              ccSwitchTargetID={ccSwitchTargetID}
              ccSwitchModel={ccSwitchModel}
              selectedProtocolSet={selectedProtocolSet}
              tightViewport={tightViewport}
              quickImportRequiresModel={quickImportRequiresModel}
              actionBusy={actionBusy}
              onSelectTarget={onSelectCCSwitchTarget}
              onModelChange={onCcSwitchModelChange}
            />
          )}
          {!selectedKeySupportsClient && (
            <Text as="p" display="block" xstyle={[styles.hint, styles.hintWarning]} role="status">
              <Text as="span" type="inherit" xstyle={styles.hintGlyph} aria-hidden="true">
                ▲
              </Text>
              {t('home.ledger.connection.protocolUnavailable', {
                client: quickImportClientLabel,
                protocol: currentRequiredProtocol ?? '',
              })}
            </Text>
          )}
          {quickImportRequiresModel && !ccSwitchModel.trim() && (
            <Text as="p" display="block" xstyle={[styles.hint, styles.hintWarning]} role="status">
              <Text as="span" type="inherit" xstyle={styles.hintGlyph} aria-hidden="true">
                ▲
              </Text>
              {t('home.ledger.connection.ccSwitchModelRequired')}
            </Text>
          )}
          <GatewayGuide {...props} />
        </Stack>
      </Stack>
    </>
  )
}

function GatewayGuide(props: GatewayConnectionViewProps) {
  const {
    t,
    clientID,
    selectedKeySupportsClient,
    quickImportRequiresModel,
    ccSwitchModel,
    currentClient,
    copySucceeded,
    actionBusy,
    maskedSnippet,
    clientFieldList,
    configurationLanguage,
    copyConfigurationLabel,
    onCopyConfiguration,
    onCopyField,
  } = props
  return (
    <Stack xstyle={styles.guide}>
      {currentClient.configKind === 'snippet' ? (
        <VStack xstyle={styles.guideColumn}>
          <Text as="p" display="block" xstyle={styles.guideCaption}>
            <Text as="span" type="inherit">
              {configurationLanguage}
            </Text>
            <Button
              variant="ghost"
              size="sm"
              isIconOnly
              label={copyConfigurationLabel}
              icon={
                copySucceeded('configuration') ? (
                  <Icon icon={Check} size="sm" />
                ) : (
                  <Icon icon={Copy} size="sm" />
                )
              }
              isLoading={actionBusy}
              isDisabled={
                !selectedKeySupportsClient ||
                actionBusy ||
                (quickImportRequiresModel && !ccSwitchModel.trim())
              }
              onClick={onCopyConfiguration}
            />
          </Text>
          <CodeBlock
            code={maskedSnippet}
            language="json"
            title={configurationLanguage}
            hasLanguageLabel={false}
            container="section"
            width="100%"
            isWrapped
            xstyle={styles.guideCode}
          />
        </VStack>
      ) : (
        <section {...stylex.props(styles.guideColumn)}>
          <Text as="p" display="block" xstyle={styles.guideCaption}>
            {t('home.ledger.connection.fieldsTitle')}
          </Text>
          <dl {...stylex.props(styles.fields)}>
            {clientFieldList.map((field) => (
              <Stack key={field.id} xstyle={styles.fieldRow}>
                <dt {...stylex.props(styles.fieldTerm)}>
                  {t(`home.ledger.connection.fields.${field.id}` as MessageId)}
                </dt>
                <dd {...stylex.props(styles.fieldValue)}>
                  <code {...stylex.props(styles.fieldCode)}>{field.value}</code>
                  <Button
                    variant="ghost"
                    size="sm"
                    isIconOnly
                    label={t('home.ledger.connection.copyField', {
                      field: t(`home.ledger.connection.fields.${field.id}` as MessageId),
                    })}
                    icon={
                      copySucceeded(field.id) ? (
                        <Icon icon={Check} size="sm" />
                      ) : (
                        <Icon icon={Copy} size="sm" />
                      )
                    }
                    isLoading={field.secret ? actionBusy : false}
                    isDisabled={!selectedKeySupportsClient || actionBusy}
                    onClick={() => onCopyField(field)}
                  />
                </dd>
              </Stack>
            ))}
          </dl>
        </section>
      )}
      <GatewaySteps t={t} clientID={clientID} steps={currentClient.steps} />
    </Stack>
  )
}

function GatewaySteps({
  t,
  clientID,
  steps,
}: {
  t: GatewayConnectionViewProps['t']
  clientID: GatewayClientID
  steps: number
}) {
  return (
    <section {...stylex.props(styles.guideColumn)}>
      <Text as="p" display="block" xstyle={styles.guideCaption}>
        {t('home.ledger.connection.stepsTitle')}
      </Text>
      <VStack as="ol" xstyle={styles.steps}>
        {Array.from({ length: steps }, (_, index) => index + 1).map((step) => (
          <VStack as="li" key={step} xstyle={styles.step}>
            <Text as="span" type="inherit" xstyle={styles.stepNumber} aria-hidden="true">
              {String(step).padStart(2, '0')}
            </Text>
            <Text as="p" display="block" xstyle={styles.stepText}>
              {t(`home.ledger.connection.steps.${clientID}.s${step}` as MessageId)}
            </Text>
          </VStack>
        ))}
      </VStack>
    </section>
  )
}
