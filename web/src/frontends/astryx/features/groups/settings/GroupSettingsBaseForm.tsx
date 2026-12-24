import {
  Button,
  Selector,
  Switch,
  TextInput,
  useCollapsible,
  Heading,
  VStack,
  Text,
  HStack,
  Stack,
} from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'

import { type ReactNode } from 'react'
import { createPortal } from 'react-dom'

import type { ChannelParamsDto } from '@shared/control/types'
import type { ChannelDto, ChannelFieldDto } from '@shared/control/resources/channels'
import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'

import { useT } from '../../../app/i18n'
import { BaseURLSuggestionNotice } from '../../import/BaseURLSuggestionNotice'
import { groupSettingsBaseFormStyles as styles } from './group-settings-base-form.styles'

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
    <>
      <Text as="p" display="block" xstyle={styles.hint} data-gptload-mono>
        {props.baseURLPreview}
      </Text>
      {props.baseURLVersionWarning && (
        <Text as="p" display="block" xstyle={styles.warning} role="status">
          {props.baseURLVersionWarning}
        </Text>
      )}
      {props.baseURLMigrationWarning && (
        <Text as="p" display="block" xstyle={styles.warning} role="status">
          {props.baseURLMigrationWarning}
        </Text>
      )}
      <HStack xstyle={styles.testRow}>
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
      </HStack>
      <Text
        as="div"
        type="inherit"
        display="block"
        {...disclosure.regionProps}
        hidden={!disclosure.isOpen}
      >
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
      </Text>
    </>
  )
}

function TestFeedback(props: BaseURLTestProps) {
  const t = useT()
  return (
    <>
      {props.savedCredentialUnavailable && (
        <Text as="p" display="block" xstyle={styles.warning} role="status">
          {t('group.settings.baseURLHint.channelChanged')}
        </Text>
      )}
      {props.baseURLTestResult === 'success' && (
        <Text as="p" display="block" xstyle={styles.hint} role="status">
          {t('group.settings.baseURLHint.success')}
        </Text>
      )}
      {props.baseURLTestResult === 'error' && (
        <Text as="p" display="block" xstyle={styles.error} role="alert">
          {t('group.settings.baseURLHint.error')}
        </Text>
      )}
      {props.baseURLTestHint !== undefined && (
        <Text as="p" display="block" xstyle={styles.warning} role="status">
          {props.baseURLTestHint}
        </Text>
      )}
      {props.baseURLSuggestion && (
        <Text as="div" type="inherit" display="block" xstyle={styles.suggestion}>
          <BaseURLSuggestionNotice
            suggestion={props.baseURLSuggestion}
            currentBaseURL={props.params.base_url ?? ''}
            disabled={props.pending || props.paramsDisabled}
            onApply={props.onApplyBaseURLSuggestion}
          />
        </Text>
      )}
    </>
  )
}

function BaseURLTestControls(props: BaseURLTestProps) {
  return (
    <>
      <TestActionButtons {...props} />
      <TestFeedback {...props} />
    </>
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
      xstyle={styles.retryAction}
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
    <Stack key={field.key} xstyle={styles.field}>
      <Text
        as="div"
        type="inherit"
        display="block"
        xstyle={compact ? styles.compactLabelRow : styles.fieldLabel}
      >
        <Text as="span" type="inherit" xstyle={styles.fieldLabel}>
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
      </Text>
      <TextInput
        label={label}
        isLabelHidden
        type="text"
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
        controlXstyle={[styles.mono, compact && styles.compactControl]}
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
    <Stack xstyle={styles.field}>
      {compact && (
        <Text as="span" type="inherit" xstyle={styles.compactLabelRow}>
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
        controlXstyle={[styles.channelControl, compact && styles.compactControl]}
        onChange={(value) => {
          const channel = channels.find((item) => item.channel_id === value)
          if (channel) onChannelSelect(channel)
        }}
      />
      {!compact && (
        <small id="settings-channel-help" {...stylex.props(styles.fieldHint)}>
          {t('group.settings.base.channelHelp')}
        </small>
      )}
      {channelsLoading && <small role="status">{t('import.presets.loading')}</small>}
      {channelsError && channels.length === 0 && (
        <Text as="div" type="inherit" display="block" role="alert">
          {t('import.presets.loadFailed')}{' '}
          <Button
            variant="ghost"
            size="sm"
            label={t('common.retry')}
            xstyle={styles.retryAction}
            onClick={onChannelsRetry}
          />
        </Text>
      )}
    </Stack>
  )
}

function EnabledSwitchRow({ props, t }: { props: BaseFormProps; t: BaseFormTranslate }) {
  return (
    <HStack xstyle={styles.switchRow}>
      <Text as="span" type="inherit" xstyle={styles.switchCopy}>
        <strong {...stylex.props(styles.switchTitle)}>{t('group.settings.base.enabled')}</strong>
        <small {...stylex.props(styles.switchHint)}>{t('group.settings.base.enabledHelp')}</small>
      </Text>
      <Switch
        label={t('group.settings.base.enabled')}
        isLabelHidden
        value={props.enabled}
        isDisabled={props.pending || props.enabledPending}
        onChange={props.onSetEnabled}
      />
    </HStack>
  )
}

function BaseFormHeader({ props, t }: { props: BaseFormProps; t: BaseFormTranslate }) {
  if (props.unified) {
    return (
      <VStack as="header" xstyle={styles.cardHeader}>
        <HStack xstyle={styles.headerGroup}>
          <Heading level={3} xstyle={styles.sectionHeading}>
            {t('group.settings.base.cardTitle')}
          </Heading>
          {(props.selectedChannel || props.channelId) && (
            <Text as="span" type="inherit" xstyle={styles.channelBadge}>
              {props.selectedChannel?.name || props.channelId}
            </Text>
          )}
        </HStack>
        <HStack xstyle={styles.headerGroup}>{props.siteAccessHeader}</HStack>
      </VStack>
    )
  }
  if (!props.showTitle && !props.showDescription) return null
  return (
    <VStack as="header">
      {props.showTitle && (
        <Heading level={3} xstyle={styles.sectionHeading}>
          {t('group.settings.sections.general')}
        </Heading>
      )}
      {props.showDescription && (
        <Text as="p" display="block" xstyle={styles.sectionDescription}>
          {t('group.settings.base.description')}
        </Text>
      )}
    </VStack>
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
    <Stack xstyle={[styles.grid, props.unified && styles.cardGrid]}>
      {!props.connectionPanelOpen && (
        <Stack xstyle={styles.field}>
          <Text
            as="span"
            type="inherit"
            xstyle={props.unified ? styles.compactLabelRow : styles.fieldLabel}
          >
            {t('group.settings.base.name')}
          </Text>
          <TextInput
            label={t('group.settings.base.name')}
            isLabelHidden
            value={props.name}
            isDisabled={props.pending}
            status={
              props.nameError !== '' ? { type: 'error', message: props.nameError } : undefined
            }
            onChange={props.onNameChange}
            controlXstyle={props.unified ? styles.compactControl : undefined}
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
      {props.providerField && (
        <Text as="div" type="inherit" display="block" xstyle={styles.cardProvider}>
          {props.providerField}
        </Text>
      )}
      {props.siteAccessFields}

      {!props.hideConnectionFields &&
        props.paramFields.map((field) => {
          if (field.key !== 'base_url' || !props.connectionPanelOpen) return renderParam(field)
          return (
            <Stack key={field.key} xstyle={styles.field}>
              {testControls}
            </Stack>
          )
        })}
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
    <section
      id={props.connectionPanelOpen ? 'settings-connection-panel' : 'settings-general'}
      {...stylex.props(styles.section, props.unified && styles.panelSection)}
    >
      <BaseFormHeader props={props} t={t} />
      <BaseFormGrid props={props} t={t} />
    </section>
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
    <Stack xstyle={styles.temporaryKeyPanel}>
      <Heading level={4} xstyle={styles.temporaryKeyTitle}>
        {t('group.settings.baseURLHint.temporaryKeyTitle')}
      </Heading>
      <Text as="p" display="block" xstyle={styles.hint}>
        {t('group.settings.baseURLHint.temporaryKeyHelp')}
      </Text>
      <TextInput
        label={t('group.settings.baseURLHint.credential')}
        isLabelHidden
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
        controlXstyle={styles.mono}
      />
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
  )
}
