import * as stylex from '@stylexjs/stylex'
import { Button, CodeBlock, Selector, Icon, VStack, Text } from '@astryxdesign/core'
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
      <div {...stylex.props(styles.toolbar)}>
        <div {...stylex.props(styles.keyField)}>
          <label {...stylex.props(styles.label)} htmlFor="gateway-access-key">
            {t('home.ledger.connection.accessKey')}
          </label>
          <div {...stylex.props(styles.keyControl)}>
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
            <span {...stylex.props(styles.keyCopy)}>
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
            </span>
          </div>
        </div>
        <div {...stylex.props(styles.clients)}>
          <span id="gateway-client-label" {...stylex.props(styles.label)}>
            {t('home.ledger.connection.clients.label')}
          </span>
          <ClientPicker
            value={clientID}
            protocols={selectedKey?.protocols ?? []}
            disabled={actionBusy}
            onChange={props.onClientChange}
          />
        </div>
      </div>
      <div {...stylex.props(styles.panel)}>
        <VStack as="header" xstyle={styles.panelHeader}>
          <span {...stylex.props(styles.panelTitle)}>
            <strong {...stylex.props(styles.panelTitleStrong)}>{clientLabel(clientID)}</strong>
            <span {...stylex.props(styles.panelTitleKind)}>{selectedClientKind(clientID)}</span>
          </span>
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
        <div {...stylex.props(styles.panelBody)}>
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
              <span {...stylex.props(styles.hintGlyph)} aria-hidden="true">
                ▲
              </span>
              {t('home.ledger.connection.protocolUnavailable', {
                client: quickImportClientLabel,
                protocol: currentRequiredProtocol ?? '',
              })}
            </Text>
          )}
          {quickImportRequiresModel && !ccSwitchModel.trim() && (
            <Text as="p" display="block" xstyle={[styles.hint, styles.hintWarning]} role="status">
              <span {...stylex.props(styles.hintGlyph)} aria-hidden="true">
                ▲
              </span>
              {t('home.ledger.connection.ccSwitchModelRequired')}
            </Text>
          )}
          <GatewayGuide {...props} />
        </div>
      </div>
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
    <div {...stylex.props(styles.guide)}>
      {currentClient.configKind === 'snippet' ? (
        <div {...stylex.props(styles.guideColumn)}>
          <Text as="p" display="block" xstyle={styles.guideCaption}>
            <span>{configurationLanguage}</span>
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
        </div>
      ) : (
        <section {...stylex.props(styles.guideColumn)}>
          <Text as="p" display="block" xstyle={styles.guideCaption}>{t('home.ledger.connection.fieldsTitle')}</Text>
          <dl {...stylex.props(styles.fields)}>
            {clientFieldList.map((field) => (
              <div key={field.id} {...stylex.props(styles.fieldRow)}>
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
              </div>
            ))}
          </dl>
        </section>
      )}
      <GatewaySteps t={t} clientID={clientID} steps={currentClient.steps} />
    </div>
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
      <Text as="p" display="block" xstyle={styles.guideCaption}>{t('home.ledger.connection.stepsTitle')}</Text>
      <VStack as="ol" xstyle={styles.steps}>
        {Array.from({ length: steps }, (_, index) => index + 1).map((step) => (
          <VStack as="li" key={step} xstyle={styles.step}>
            <span {...stylex.props(styles.stepNumber)} aria-hidden="true">
              {String(step).padStart(2, '0')}
            </span>
            <Text as="p" display="block" xstyle={styles.stepText}>
              {t(`home.ledger.connection.steps.${clientID}.s${step}` as MessageId)}
            </Text>
          </VStack>
        ))}
      </VStack>
    </section>
  )
}
