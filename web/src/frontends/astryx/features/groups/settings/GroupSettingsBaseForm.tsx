import {
  Badge,
  Banner,
  Button,
  Card,
  Code,
  Divider,
  Grid,
  Heading,
  Selector,
  Stack,
  Switch,
  Text,
  TextInput,
  useCollapsible,
} from '@astryxdesign/core'

import { type ReactNode } from 'react'
import { createPortal } from 'react-dom'

import type { ChannelParamsDto } from '@shared/control/types'
import type { ChannelDto, ChannelFieldDto } from '@shared/control/resources/channels'
import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'

import { useT } from '../../../app/i18n'
import { InlineNotice } from '../../../components/InlineNotice'
import { monoInputStyle } from '../../../components/mono-input-style'
import { BaseURLSuggestionNotice } from '../../import/BaseURLSuggestionNotice'

type BaseFormProps = {
  section: 'general' | 'routing'
  channelId: string
  channels: readonly ChannelDto[]
  selectedChannel: ChannelDto | null
  channelsLoading: boolean
  channelsError: boolean
  paramFields: ChannelFieldDto[]
  params: ChannelParamsDto
  name: string

  baseURLPreview: string
  baseURLVersionWarning?: string
  baseURLMigrationWarning?: string
  baseURLSuggestion: ModelDiscoveryBaseURLSuggestion | null
  baseURLTestPending?: boolean
  baseURLTestResult?: 'success' | 'error' | null
  baseURLTestHint?: string
  savedCredentialUnavailable?: boolean
  temporaryKeyOpen?: boolean
  onTemporaryKeyOpenChange: (open: boolean) => void
  temporaryCredential: string
  onTemporaryCredentialChange: (value: string) => void
  onTestBaseURL: () => void
  onTestBaseURLWithTemporaryKey: () => void
  connectionPanelOpen?: boolean
  groupConnectionSettings?: ReactNode
  onApplyBaseURLSuggestion: (baseURL: string) => void

  enabled: boolean
  enabledPending?: boolean
  pending: boolean
  paramsDisabled?: boolean
  nameError: string
  paramErrors: Record<string, string>
  showTitle?: boolean
  showDescription?: boolean
  unified?: boolean
  hideConnectionFields?: boolean
  headerActionsTarget?: HTMLElement | null
  siteAccessFields: ReactNode
  siteAccessHeader?: ReactNode
  providerField?: ReactNode

  onParamChange: (key: string, value: string | null) => void
  onChannelSelect: (channel: ChannelDto) => void
  onChannelsRetry: () => void
  onNameChange: (value: string) => void

  onSetEnabled: (value: boolean) => void
}

type BaseFormTranslate = ReturnType<typeof useT>

function isOptionalBaseURL(field: ChannelFieldDto): boolean {
  return field.key === 'base_url' && !field.required
}

function parameterHelp(field: ChannelFieldDto, channelId: string, t: BaseFormTranslate): string {
  if (field.key === 'base_url') {
    if (channelId === 'gpt_load') return t('group.settings.base.gptLoadUrlDescription')
    if (channelId === 'newapi') return t('group.settings.base.newApiUrlDescription')
    if (channelId === 'cliproxyapi') return t('group.settings.base.cpaUrlDescription')
    if (channelId === 'sub2api') return t('group.settings.base.sub2ApiUrlDescription')
  }

  return t('group.settings.base.urlWarning')
}

function updateParam(
  field: ChannelFieldDto,
  value: string,
  onParamChange: BaseFormProps['onParamChange'],
): void {
  if (isOptionalBaseURL(field) && !value.trim()) {
    onParamChange(field.key, null)
    return
  }
  onParamChange(field.key, value)
}

type BaseURLTestProps = Pick<
  BaseFormProps,
  | 'params'
  | 'baseURLPreview'
  | 'baseURLVersionWarning'
  | 'baseURLMigrationWarning'
  | 'baseURLSuggestion'
  | 'baseURLTestPending'
  | 'baseURLTestResult'
  | 'baseURLTestHint'
  | 'savedCredentialUnavailable'
  | 'temporaryKeyOpen'
  | 'onTemporaryKeyOpenChange'
  | 'temporaryCredential'
  | 'onTemporaryCredentialChange'
  | 'onTestBaseURL'
  | 'onTestBaseURLWithTemporaryKey'
  | 'onApplyBaseURLSuggestion'
  | 'pending'
  | 'paramsDisabled'
>

function placeholderFor(
  field: ChannelFieldDto,
  compact: boolean,
  selectedChannel: ChannelDto | null,
  t: BaseFormTranslate,
): string | undefined {
  if (!compact || !selectedChannel?.default_base_url) return undefined
  if (field.required) return selectedChannel.default_base_url
  return t('group.settings.base.defaultUrlPlaceholder', {
    url: selectedChannel.default_base_url,
  })
}

function TestActionButtons(props: BaseURLTestProps) {
  const t = useT()
  const disclosure = useCollapsible({
    isCollapsible: { isOpen: props.temporaryKeyOpen, onOpenChange: props.onTemporaryKeyOpenChange },
  })
  return (
    <Stack gap={2}>
      <Code color="secondary" data-gptload-mono>
        {props.baseURLPreview}
      </Code>
      {props.baseURLVersionWarning && (
        <InlineNotice tone="warning">
          {props.baseURLVersionWarning}
        </InlineNotice>
      )}
      {props.baseURLMigrationWarning && (
        <InlineNotice tone="warning">
          {props.baseURLMigrationWarning}
        </InlineNotice>
      )}
      <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
        <Button
          size="sm"
          variant="secondary"
          label={
            props.baseURLTestPending
              ? t('group.settings.baseURLHint.testing')
              : t('group.settings.baseURLHint.test')
          }
          isDisabled={
            props.pending ||
            props.paramsDisabled ||
            props.baseURLTestPending ||
            props.baseURLTestHint !== undefined ||
            props.savedCredentialUnavailable
          }
          onClick={props.onTestBaseURL}
        />
        <Button
          size="sm"
          variant="ghost"
          label={t('group.settings.baseURLHint.temporaryKey')}
          {...disclosure.triggerProps}
          isDisabled={props.pending || props.paramsDisabled || props.baseURLTestPending}
        />
      </Stack>
      <Stack {...disclosure.regionProps} hidden={!disclosure.isOpen} gap={2}>
        {disclosure.isOpen && (
          <TemporaryKeyControls
            temporaryCredential={props.temporaryCredential}
            pending={props.pending}
            paramsDisabled={props.paramsDisabled ?? false}
            baseURLTestPending={props.baseURLTestPending ?? false}
            baseURLTestHint={props.baseURLTestHint}
            onTemporaryCredentialChange={props.onTemporaryCredentialChange}
            onTestBaseURLWithTemporaryKey={props.onTestBaseURLWithTemporaryKey}
          />
        )}
      </Stack>
    </Stack>
  )
}

function TestFeedback(props: BaseURLTestProps) {
  const t = useT()
  return (
    <Stack gap={2}>
      {props.savedCredentialUnavailable && (
        <InlineNotice tone="warning">
          {t('group.settings.baseURLHint.channelChanged')}
        </InlineNotice>
      )}
      {props.baseURLTestResult === 'success' && (
        <Text as="p" type="supporting" color="secondary" role="status">
          {t('group.settings.baseURLHint.success')}
        </Text>
      )}
      {props.baseURLTestResult === 'error' && (
        <InlineNotice tone="danger">
          {t('group.settings.baseURLHint.error')}
        </InlineNotice>
      )}
      {props.baseURLTestHint !== undefined && (
        <InlineNotice tone="warning">
          {props.baseURLTestHint}
        </InlineNotice>
      )}
      {props.baseURLSuggestion && (
        <BaseURLSuggestionNotice
          suggestion={props.baseURLSuggestion}
          currentBaseURL={props.params.base_url ?? ''}
          disabled={props.pending || props.paramsDisabled}
          onApply={props.onApplyBaseURLSuggestion}
        />
      )}
    </Stack>
  )
}

function BaseURLTestControls(props: BaseURLTestProps) {
  return (
    <Stack gap={2}>
      <TestActionButtons {...props} />
      <TestFeedback {...props} />
    </Stack>
  )
}

type ParamFieldProps = {
  field: ChannelFieldDto
  compact: boolean
  channelId: string
  selectedChannel: ChannelDto | null
  params: ChannelParamsDto
  paramErrors: Record<string, string>
  pending: boolean
  paramsDisabled: boolean
  t: BaseFormTranslate
  onParamChange: BaseFormProps['onParamChange']
  testControls: ReactNode
}

function FillDefaultButton({
  field,
  selectedChannel,
  pending,
  paramsDisabled,
  t,
  onParamChange,
}: {
  field: ChannelFieldDto
  selectedChannel: ChannelDto | null
  pending: boolean
  paramsDisabled: boolean
  t: BaseFormTranslate
  onParamChange: BaseFormProps['onParamChange']
}) {
  if (!compact_default(field, selectedChannel)) return null
  return (
    <Button
      size="sm"
      variant="ghost"
      label={t('group.settings.base.fillDefaultUrl')}
      isDisabled={pending || paramsDisabled}
      onClick={() => updateParam(field, selectedChannel!.default_base_url!, onParamChange)}
    />
  )
}
function compact_default(field: ChannelFieldDto, selectedChannel: ChannelDto | null): boolean {
  return !field.required && Boolean(selectedChannel?.default_base_url)
}

function ParamField({
  field,
  compact,
  channelId,
  selectedChannel,
  params,
  paramErrors,
  pending,
  paramsDisabled,
  t,
  onParamChange,
  testControls,
}: ParamFieldProps) {
  const error = paramErrors[field.key]
  const label = field.key === 'base_url' ? t('group.settings.base.upstreamUrl') : field.label
  return (
    <Stack key={field.key} gap={1}>
      <Stack direction="horizontal" align="center" justify="between" gap={1}>
        <Text as="span" type="supporting" weight="semibold" color="secondary">
          {label}
        </Text>
        {compact && (
          <FillDefaultButton
            field={field}
            selectedChannel={selectedChannel}
            pending={pending}
            paramsDisabled={paramsDisabled}
            t={t}
            onParamChange={onParamChange}
          />
        )}
      </Stack>
      <TextInput
        label={label}
        isLabelHidden
        type="text"
        size="sm"
        value={params[field.key] ?? ''}
        placeholder={placeholderFor(field, compact, selectedChannel, t)}
        isDisabled={pending || paramsDisabled}
        isRequired={field.required}
        status={error ? { type: 'error', message: error } : undefined}
        description={
          !compact && error === undefined && field.input_kind === 'url'
            ? parameterHelp(field, channelId, t)
            : undefined
        }
        onChange={(value) => updateParam(field, value, onParamChange)}
        controlStyle={monoInputStyle}
      />
      {!compact && field.key === 'base_url' && testControls}
    </Stack>
  )
}

type ChannelFieldProps = Pick<
  BaseFormProps,
  | 'channelId'
  | 'channels'
  | 'selectedChannel'
  | 'channelsLoading'
  | 'channelsError'
  | 'pending'
  | 'onChannelSelect'
  | 'onChannelsRetry'
> & {
  compact: boolean
  t: BaseFormTranslate
}

function ChannelField({
  compact,
  channelId,
  channels,
  selectedChannel,
  channelsLoading,
  channelsError,
  pending,
  onChannelSelect,
  onChannelsRetry,
  t,
}: ChannelFieldProps) {
  const channelOptions = [
    ...(!selectedChannel && channelId ? [{ value: channelId, label: channelId }] : []),
    ...channels.map((channel) => ({
      value: channel.channel_id,
      label: channel.name,
    })),
  ]
  return (
    <Stack gap={1}>
      {compact && (
        <Text as="span" type="supporting" weight="semibold" color="secondary">
          {t('group.settings.base.channel')}
        </Text>
      )}
      <Selector
        id="settings-channel"
        label={t('group.settings.base.channel')}
        isLabelHidden={compact}
        options={channelOptions}
        value={channelId}
        isDisabled={pending || (channels.length === 0 && (channelsLoading || channelsError))}
        aria-describedby={compact ? undefined : 'settings-channel-help'}
        size="sm"
        variant="input"
        width="100%"
        onChange={(value) => {
          const channel = channels.find((item) => item.channel_id === value)
          if (channel) onChannelSelect(channel)
        }}
      />
      {!compact && (
        <Text as="span" id="settings-channel-help" type="supporting" color="secondary">
          {t('group.settings.base.channelHelp')}
        </Text>
      )}
      {channelsLoading && (
        <Text as="span" type="supporting" color="secondary" role="status">
          {t('import.presets.loading')}
        </Text>
      )}
      {channelsError && channels.length === 0 && (
        <Banner
          status="error"
          role="alert"
          title={t('import.presets.loadFailed')}
          endContent={
            <Button
              variant="ghost"
              size="sm"
              label={t('common.retry')}
              onClick={onChannelsRetry}
            />
          }
        />
      )}
    </Stack>
  )
}

function EnabledSwitchRow({ props, t }: { props: BaseFormProps; t: BaseFormTranslate }) {
  return (
    <Stack direction="horizontal" align="center" justify="between" gap={2}>
      <Stack gap={0}>
        <Text as="span" type="body" weight="semibold">
          {t('group.settings.base.enabled')}
        </Text>
        <Text as="span" type="supporting" color="secondary">
          {t('group.settings.base.enabledHelp')}
        </Text>
      </Stack>
      <Switch
        label={t('group.settings.base.enabled')}
        isLabelHidden
        value={props.enabled}
        isDisabled={props.pending || props.enabledPending}
        onChange={props.onSetEnabled}
      />
    </Stack>
  )
}

function BaseFormHeader({ props, t }: { props: BaseFormProps; t: BaseFormTranslate }) {
  if (props.unified) {
    return (
      <Stack as="header" gap={0}>
        <Stack direction="horizontal" align="center" justify="between" gap={3} paddingBlock={2} wrap="wrap">
          <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
            <Heading level={3}>{t('group.settings.base.cardTitle')}</Heading>
            {(props.selectedChannel || props.channelId) && (
              <Badge
                variant="neutral"
                label={props.selectedChannel?.name || props.channelId}
              />
            )}
          </Stack>
          <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
            {props.siteAccessHeader}
          </Stack>
        </Stack>
        <Divider />
      </Stack>
    )
  }
  if (!props.showTitle && !props.showDescription) return null
  return (
    <Stack as="header" gap={1}>
      {props.showTitle && <Heading level={3}>{t('group.settings.sections.general')}</Heading>}
      {props.showDescription && (
        <Text as="p" type="supporting" color="secondary">
          {t('group.settings.base.description')}
        </Text>
      )}
    </Stack>
  )
}

function BaseFormGrid({ props, t }: { props: BaseFormProps; t: BaseFormTranslate }) {
  const testControls = (
    <BaseURLTestControls
      params={props.params}
      baseURLPreview={props.baseURLPreview}
      baseURLVersionWarning={props.baseURLVersionWarning}
      baseURLMigrationWarning={props.baseURLMigrationWarning}
      baseURLSuggestion={props.baseURLSuggestion}
      baseURLTestPending={props.baseURLTestPending}
      baseURLTestResult={props.baseURLTestResult}
      baseURLTestHint={props.baseURLTestHint}
      savedCredentialUnavailable={props.savedCredentialUnavailable}
      temporaryKeyOpen={props.temporaryKeyOpen}
      onTemporaryKeyOpenChange={props.onTemporaryKeyOpenChange}
      temporaryCredential={props.temporaryCredential}
      onTemporaryCredentialChange={props.onTemporaryCredentialChange}
      onTestBaseURL={props.onTestBaseURL}
      onTestBaseURLWithTemporaryKey={props.onTestBaseURLWithTemporaryKey}
      onApplyBaseURLSuggestion={props.onApplyBaseURLSuggestion}
      pending={props.pending}
      paramsDisabled={props.paramsDisabled}
    />
  )

  const renderParam = (field: ChannelFieldDto, compact = false) => (
    <ParamField
      key={field.key}
      field={field}
      compact={compact}
      channelId={props.channelId}
      selectedChannel={props.selectedChannel}
      params={props.params}
      paramErrors={props.paramErrors}
      pending={props.pending}
      paramsDisabled={props.paramsDisabled ?? false}
      t={t}
      onParamChange={props.onParamChange}
      testControls={testControls}
    />
  )

  const switchRow = <EnabledSwitchRow props={props} t={t} />

  return (
    <Stack gap={3} paddingBlock={props.unified ? 3 : 0}>
      <Grid columns={{ minWidth: 280, max: 2 }} gap={props.unified ? 4 : 3} align="end">
        {!props.connectionPanelOpen && (
          <Stack gap={1}>
            <Text as="span" type="supporting" weight="semibold" color="secondary">
              {t('group.settings.base.name')}
            </Text>
            <TextInput
              label={t('group.settings.base.name')}
              isLabelHidden
              size="sm"
              value={props.name}
              isDisabled={props.pending}
              status={
                props.nameError !== '' ? { type: 'error', message: props.nameError } : undefined
              }
              onChange={props.onNameChange}
            />
          </Stack>
        )}
        {props.hideConnectionFields && (
          <ChannelField
            compact
            channelId={props.channelId}
            channels={props.channels}
            selectedChannel={props.selectedChannel}
            channelsLoading={props.channelsLoading}
            channelsError={props.channelsError}
            pending={props.pending}
            onChannelSelect={props.onChannelSelect}
            onChannelsRetry={props.onChannelsRetry}
            t={t}
          />
        )}
        {props.hideConnectionFields &&
          props.paramFields
            .filter((field) => field.key === 'base_url')
            .map((field) => renderParam(field, true))}
        {props.providerField}

        {!props.hideConnectionFields &&
          props.paramFields.map((field) => {
            if (field.key !== 'base_url' || !props.connectionPanelOpen) return renderParam(field)
            return <Stack key={field.key}>{testControls}</Stack>
          })}
      </Grid>

      {props.siteAccessFields}

      {props.unified && props.headerActionsTarget
        ? createPortal(
            <>
              {props.groupConnectionSettings}
              {switchRow}
            </>,
            props.headerActionsTarget,
          )
        : !props.connectionPanelOpen && switchRow}
    </Stack>
  )
}

export function GroupSettingsBaseForm(props: BaseFormProps) {
  const t = useT()
  if (props.section !== 'general') return null

  return (
    <Stack
      as="section"
      id={props.connectionPanelOpen ? 'settings-connection-panel' : 'settings-general'}
      gap={props.unified ? 0 : 2}
    >
      <BaseFormHeader props={props} t={t} />
      <BaseFormGrid props={props} t={t} />
    </Stack>
  )
}

function TemporaryKeyControls({
  temporaryCredential,
  pending,
  paramsDisabled,
  baseURLTestPending,
  baseURLTestHint,
  onTemporaryCredentialChange,
  onTestBaseURLWithTemporaryKey,
}: {
  temporaryCredential: string
  pending: boolean
  paramsDisabled: boolean
  baseURLTestPending: boolean
  baseURLTestHint?: string
  onTemporaryCredentialChange: (value: string) => void
  onTestBaseURLWithTemporaryKey: () => void
}) {
  const t = useT()
  return (
    <Card variant="muted" padding={3}>
      <Stack gap={2}>
        <Heading level={4}>{t('group.settings.baseURLHint.temporaryKeyTitle')}</Heading>
        <Text as="p" type="supporting" color="secondary">
          {t('group.settings.baseURLHint.temporaryKeyHelp')}
        </Text>
        <TextInput
          label={t('group.settings.baseURLHint.credential')}
          isLabelHidden
          size="sm"
          type="password"
          value={temporaryCredential}
          placeholder={t('group.settings.baseURLHint.credentialPlaceholder')}
          isDisabled={pending || paramsDisabled || baseURLTestPending}
          autoComplete="off"
          onChange={onTemporaryCredentialChange}
          onKeyDown={(event) => {
            if (event.key === 'Enter') {
              event.preventDefault()
              onTestBaseURLWithTemporaryKey()
            }
          }}
          controlStyle={monoInputStyle}
        />
        <Stack direction="horizontal">
          <Button
            size="sm"
            variant="secondary"
            label={t('group.settings.baseURLHint.test')}
            isDisabled={
              pending ||
              paramsDisabled ||
              baseURLTestPending ||
              temporaryCredential.trim() === '' ||
              baseURLTestHint !== undefined
            }
            onClick={onTestBaseURLWithTemporaryKey}
          />
        </Stack>
      </Stack>
    </Card>
  )
}
