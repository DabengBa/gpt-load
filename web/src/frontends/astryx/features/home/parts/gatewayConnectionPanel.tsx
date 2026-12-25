import {
  Badge,
  Banner,
  Button,
  Card,
  Code,
  CodeBlock,
  Divider,
  Grid,
  Icon,
  Selector,
  Stack,
  StackItem,
  Text,
} from '@astryxdesign/core'
import { Check, Copy, Zap } from 'lucide-react'

import { ClientPicker } from '../ClientPicker'
import type { GatewayClientID } from '@shared/domain/home/gateway-clients'
import type { MessageId } from '@shared/i18n/message-ids'
import { GatewayCcSwitch } from './gatewayCcSwitch'
import type { GatewayConnectionViewProps } from './gatewayConnectionView'

export function GatewayConnectionPanel(props: GatewayConnectionViewProps) {
  const {
    t,
    clientID,
    selectedKey,
    selectedProtocolSet,
    ccSwitchTargetID,
    ccSwitchModel,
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
    <Stack direction="vertical" gap={3}>
      <Stack direction="horizontal" align="end" gap={4} wrap="wrap">
        <Stack direction="vertical" gap={1}>
          <Text as="label" type="supporting" color="secondary">
            {t('home.ledger.connection.accessKey')}
          </Text>
          <Stack direction="horizontal" align="center" gap={1}>
            <Selector
              id="gateway-access-key"
              variant="input"
              size="sm"
              label={t('home.ledger.connection.accessKey')}
              isLabelHidden
              value={String(selectedKey?.id ?? '')}
              options={props.selectOptions}
              isDisabled={actionBusy || props.selfScoped}
              onChange={props.onSelectKey}
            />
            <Button
              variant="secondary"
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
          </Stack>
        </Stack>
        <Stack direction="vertical" gap={1}>
          <Text as="span" type="supporting" color="secondary" id="gateway-client-label">
            {t('home.ledger.connection.clients.label')}
          </Text>
          <ClientPicker
            value={clientID}
            protocols={selectedKey?.protocols ?? []}
            disabled={actionBusy}
            onChange={props.onClientChange}
          />
        </Stack>
      </Stack>

      <Card padding={3}>
        <Stack direction="vertical" gap={3}>
          <Stack
            as="header"
            direction="horizontal"
            align="center"
            justify="between"
            gap={3}
            wrap="wrap"
          >
            <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
              <strong>{clientLabel(clientID)}</strong>
              <Text as="span" type="supporting" color="secondary">
                {selectedClientKind(clientID)}
              </Text>
            </Stack>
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
          </Stack>

          <Divider />

          <Stack direction="vertical" gap={3}>
            {clientID === 'cc-switch' && (
              <GatewayCcSwitch
                t={t}
                ccSwitchTargetID={ccSwitchTargetID}
                ccSwitchModel={ccSwitchModel}
                selectedProtocolSet={selectedProtocolSet}
                quickImportRequiresModel={quickImportRequiresModel}
                actionBusy={actionBusy}
                onSelectTarget={onSelectCCSwitchTarget}
                onModelChange={onCcSwitchModelChange}
              />
            )}
            {!selectedKeySupportsClient && (
              <Banner
                status="warning"
                role="status"
                title={t('home.ledger.connection.protocolUnavailable', {
                  client: quickImportClientLabel,
                  protocol: currentRequiredProtocol ?? '',
                })}
              />
            )}
            {quickImportRequiresModel && !ccSwitchModel.trim() && (
              <Banner
                status="warning"
                role="status"
                title={t('home.ledger.connection.ccSwitchModelRequired')}
              />
            )}
            <GatewayGuide {...props} />
          </Stack>
        </Stack>
      </Card>
    </Stack>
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
    <Grid columns={{ minWidth: 260 }} gap={4} align="start">
      {currentClient.configKind === 'snippet' ? (
        <Stack direction="vertical" gap={2}>
          <Stack direction="horizontal" align="center" justify="between" gap={2}>
            <Text as="span" type="supporting" color="secondary">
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
          </Stack>
          <CodeBlock
            code={maskedSnippet}
            language="json"
            title={configurationLanguage}
            hasLanguageLabel={false}
            container="section"
            width="100%"
            isWrapped
          />
        </Stack>
      ) : (
        <Stack as="section" direction="vertical" gap={2}>
          <Text as="p" type="supporting" color="secondary" display="block">
            {t('home.ledger.connection.fieldsTitle')}
          </Text>
          <Stack direction="vertical" gap={2}>
            {clientFieldList.map((field) => (
              <Stack key={field.id} direction="horizontal" align="center" gap={2} wrap="wrap">
                <Text as="span" type="supporting" color="secondary">
                  {t(`home.ledger.connection.fields.${field.id}` as MessageId)}
                </Text>
                <StackItem size="fill">
                  <Code>{field.value}</Code>
                </StackItem>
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
              </Stack>
            ))}
          </Stack>
        </Stack>
      )}
      <GatewaySteps t={t} clientID={clientID} steps={currentClient.steps} />
    </Grid>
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
    <Stack as="section" direction="vertical" gap={2}>
      <Text as="p" type="supporting" color="secondary" display="block">
        {t('home.ledger.connection.stepsTitle')}
      </Text>
      <Card padding={3}>
        <Stack as="ol" direction="vertical" gap={2}>
          {Array.from({ length: steps }, (_, index) => index + 1).map((step) => (
            <Stack as="li" key={step} direction="horizontal" align="start" gap={2}>
              <Badge variant="neutral" label={String(step).padStart(2, '0')} />
              <StackItem size="fill">
                <Text as="p" type="supporting" color="secondary" display="block">
                  {t(`home.ledger.connection.steps.${clientID}.s${step}` as MessageId)}
                </Text>
              </StackItem>
            </Stack>
          ))}
        </Stack>
      </Card>
    </Stack>
  )
}
