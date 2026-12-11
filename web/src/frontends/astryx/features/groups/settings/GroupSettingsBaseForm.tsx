import { Button, Selector, Switch, TextInput, useCollapsible } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'

import { type ReactNode } from 'react'
import { createPortal } from 'react-dom'

import type { ChannelParamsDto } from '@shared/control/types'
import type { ChannelDto, ChannelFieldDto } from '@shared/control/resources/channels'
import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'

import { useT } from '../../../app/i18n'
import { BaseURLSuggestionNotice } from '../../import/BaseURLSuggestionNotice'
import { groupSettingsBaseFormStyles as styles } from './group-settings-base-form.styles'

export function GroupSettingsBaseForm({
  section,
  channelId,
  channels,
  selectedChannel,
  channelsLoading,
  channelsError,
  paramFields,
  params,
  name,

  baseURLPreview,
  baseURLVersionWarning,
  baseURLMigrationWarning,
  baseURLSuggestion,
  baseURLTestPending = false,
  baseURLTestResult = null,
  baseURLTestHint,
  savedCredentialUnavailable = false,
  temporaryKeyOpen = false,
  onTemporaryKeyOpenChange,
  temporaryCredential,
  onTemporaryCredentialChange,
  onTestBaseURL,
  onTestBaseURLWithTemporaryKey,
  connectionPanelOpen = false,
  groupConnectionSettings,
  onApplyBaseURLSuggestion,

  enabled,
  enabledPending = false,
  pending,
  paramsDisabled = false,
  nameError,
  paramErrors,
  showTitle = true,
  showDescription = true,
  unified = false,
  hideConnectionFields = false,
  headerActionsTarget,
  siteAccessFields,
  siteAccessHeader,
  providerField,

  onParamChange,
  onChannelSelect,
  onChannelsRetry,
  onNameChange,

  onSetEnabled,
}: {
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
  onTemporaryKeyOpenChange(open: boolean): void
  temporaryCredential: string
  onTemporaryCredentialChange(value: string): void
  onTestBaseURL(): void
  onTestBaseURLWithTemporaryKey(): void
  connectionPanelOpen?: boolean
  groupConnectionSettings?: ReactNode
  onApplyBaseURLSuggestion(baseURL: string): void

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

  onParamChange(key: string, value: string | null): void
  onChannelSelect(channel: ChannelDto): void
  onChannelsRetry(): void
  onNameChange(value: string): void

  onSetEnabled(value: boolean): void
}) {
  const t = useT()
  const temporaryKeyDisclosure = useCollapsible({
    isCollapsible: { isOpen: temporaryKeyOpen, onOpenChange: onTemporaryKeyOpenChange },
  })

  function isOptionalBaseURL(field: ChannelFieldDto): boolean {
    return field.key === 'base_url' && !field.required
  }

  function updateParam(field: ChannelFieldDto, value: string): void {
    if (isOptionalBaseURL(field) && !value.trim()) {
      onParamChange(field.key, null)
      return
    }
    onParamChange(field.key, value)
  }

  function parameterHelp(field: ChannelFieldDto): string {
    if (field.key === 'base_url') {
      if (channelId === 'gpt_load') return t('group.settings.base.gptLoadUrlDescription')
      if (channelId === 'newapi') return t('group.settings.base.newApiUrlDescription')
      if (channelId === 'cliproxyapi') return t('group.settings.base.cpaUrlDescription')
      if (channelId === 'sub2api') return t('group.settings.base.sub2ApiUrlDescription')
    }

    return t('group.settings.base.urlWarning')
  }

  function renderBaseURLTestControls() {
    return (
      <>
        <p {...stylex.props(styles.hint)} data-gptload-mono>
          {baseURLPreview}
        </p>
        {baseURLVersionWarning && (
          <p {...stylex.props(styles.warning)} role="status">
            {baseURLVersionWarning}
          </p>
        )}
        {baseURLMigrationWarning && (
          <p {...stylex.props(styles.warning)} role="status">
            {baseURLMigrationWarning}
          </p>
        )}
        <div {...stylex.props(styles.testRow)}>
          <Button
            size="sm"
            variant="secondary"
            label={
              baseURLTestPending
                ? t('group.settings.baseURLHint.testing')
                : t('group.settings.baseURLHint.test')
            }
            isDisabled={
              pending ||
              paramsDisabled ||
              baseURLTestPending ||
              baseURLTestHint !== undefined ||
              savedCredentialUnavailable
            }
            onClick={onTestBaseURL}
          />
          <Button
            size="sm"
            variant="ghost"
            label={t('group.settings.baseURLHint.temporaryKey')}
            {...temporaryKeyDisclosure.triggerProps}
            isDisabled={pending || paramsDisabled || baseURLTestPending}
          />
        </div>
        <div {...temporaryKeyDisclosure.regionProps} hidden={!temporaryKeyDisclosure.isOpen}>
          {temporaryKeyDisclosure.isOpen && (
            <TemporaryKeyControls
              temporaryCredential={temporaryCredential}
              pending={pending}
              paramsDisabled={paramsDisabled}
              baseURLTestPending={baseURLTestPending}
              baseURLTestHint={baseURLTestHint}
              onTemporaryCredentialChange={onTemporaryCredentialChange}
              onTestBaseURLWithTemporaryKey={onTestBaseURLWithTemporaryKey}
            />
          )}
        </div>
        {savedCredentialUnavailable && (
          <p {...stylex.props(styles.warning)} role="status">
            {t('group.settings.baseURLHint.channelChanged')}
          </p>
        )}
        {baseURLTestResult === 'success' && (
          <p {...stylex.props(styles.hint)} role="status">
            {t('group.settings.baseURLHint.success')}
          </p>
        )}
        {baseURLTestResult === 'error' && (
          <p {...stylex.props(styles.error)} role="alert">
            {t('group.settings.baseURLHint.error')}
          </p>
        )}
        {baseURLTestHint !== undefined && (
          <p {...stylex.props(styles.warning)} role="status">
            {baseURLTestHint}
          </p>
        )}
        {baseURLSuggestion && (
          <div {...stylex.props(styles.suggestion)}>
            <BaseURLSuggestionNotice
              suggestion={baseURLSuggestion}
              currentBaseURL={params.base_url ?? ''}
              disabled={pending || paramsDisabled}
              onApply={onApplyBaseURLSuggestion}
            />
          </div>
        )}
      </>
    )
  }

  function renderParam(field: ChannelFieldDto, compact = false) {
    const error = paramErrors[field.key]
    const label = field.key === 'base_url' ? t('group.settings.base.upstreamUrl') : field.label
    return (
      <div key={field.key} {...stylex.props(styles.field)}>
        <div {...stylex.props(compact ? styles.compactLabelRow : styles.fieldLabel)}>
          <span {...stylex.props(styles.fieldLabel)}>{label}</span>
          {compact && !field.required && selectedChannel?.default_base_url && (
            <Button
              size="sm"
              variant="ghost"
              label={t('group.settings.base.fillDefaultUrl')}
              isDisabled={pending || paramsDisabled}
              xstyle={styles.retryAction}
              onClick={() => updateParam(field, selectedChannel.default_base_url)}
            />
          )}
        </div>
        <TextInput
          label={label}
          isLabelHidden
          type="text"
          value={params[field.key] ?? ''}
          placeholder={
            compact && selectedChannel?.default_base_url
              ? field.required
                ? selectedChannel.default_base_url
                : t('group.settings.base.defaultUrlPlaceholder', {
                    url: selectedChannel.default_base_url,
                  })
              : undefined
          }
          isDisabled={pending || paramsDisabled}
          isRequired={field.required}
          status={error ? { type: 'error', message: error } : undefined}
          description={
            !compact && error === undefined && field.input_kind === 'url'
              ? parameterHelp(field)
              : undefined
          }
          onChange={(value) => updateParam(field, value)}
          controlXstyle={[styles.mono, compact && styles.compactControl]}
        />
        {!compact && field.key === 'base_url' && renderBaseURLTestControls()}
      </div>
    )
  }

  function renderChannelField(compact = false) {
    const channelOptions = [
      ...(!selectedChannel && channelId ? [{ value: channelId, label: channelId }] : []),
      ...channels.map((channel) => ({
        value: channel.channel_id,
        label: channel.name,
      })),
    ]
    return (
      <div {...stylex.props(styles.field)}>
        {compact && (
          <span {...stylex.props(styles.compactLabelRow)}>{t('group.settings.base.channel')}</span>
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
          <div role="alert">
            {t('import.presets.loadFailed')}{' '}
            <Button
              variant="ghost"
              size="sm"
              label={t('common.retry')}
              xstyle={styles.retryAction}
              onClick={onChannelsRetry}
            />
          </div>
        )}
      </div>
    )
  }

  if (section !== 'general') return null

  const switchRow = (
    <div {...stylex.props(styles.switchRow)}>
      <span {...stylex.props(styles.switchCopy)}>
        <strong {...stylex.props(styles.switchTitle)}>{t('group.settings.base.enabled')}</strong>
        <small {...stylex.props(styles.switchHint)}>{t('group.settings.base.enabledHelp')}</small>
      </span>
      <Switch
        label={t('group.settings.base.enabled')}
        isLabelHidden
        value={enabled}
        isDisabled={pending || enabledPending}
        onChange={onSetEnabled}
      />
    </div>
  )

  return (
    <section
      id={connectionPanelOpen ? 'settings-connection-panel' : 'settings-general'}
      {...stylex.props(styles.section, unified && styles.panelSection)}
    >
      {unified ? (
        <header {...stylex.props(styles.cardHeader)}>
          <div {...stylex.props(styles.headerGroup)}>
            <h3 {...stylex.props(styles.sectionHeading)}>{t('group.settings.base.cardTitle')}</h3>
            {(selectedChannel || channelId) && (
              <span {...stylex.props(styles.channelBadge)}>
                {selectedChannel?.name || channelId}
              </span>
            )}
          </div>
          <div {...stylex.props(styles.headerGroup)}>{siteAccessHeader}</div>
        </header>
      ) : (
        (showTitle || showDescription) && (
          <header>
            {showTitle && (
              <h3 {...stylex.props(styles.sectionHeading)}>
                {t('group.settings.sections.general')}
              </h3>
            )}
            {showDescription && (
              <p {...stylex.props(styles.sectionDescription)}>
                {t('group.settings.base.description')}
              </p>
            )}
          </header>
        )
      )}
      <div {...stylex.props(styles.grid, unified && styles.cardGrid)}>
        {!connectionPanelOpen && (
          <div {...stylex.props(styles.field)}>
            <span {...stylex.props(unified ? styles.compactLabelRow : styles.fieldLabel)}>
              {t('group.settings.base.name')}
            </span>
            <TextInput
              label={t('group.settings.base.name')}
              isLabelHidden
              value={name}
              isDisabled={pending}
              status={nameError !== '' ? { type: 'error', message: nameError } : undefined}
              onChange={onNameChange}
              controlXstyle={unified ? styles.compactControl : undefined}
            />
          </div>
        )}
        {hideConnectionFields && renderChannelField(true)}
        {hideConnectionFields &&
          paramFields
            .filter((field) => field.key === 'base_url')
            .map((field) => renderParam(field, true))}
        {providerField && <div {...stylex.props(styles.cardProvider)}>{providerField}</div>}
        {siteAccessFields}

        {!hideConnectionFields &&
          paramFields.map((field) => {
            if (field.key !== 'base_url' || !connectionPanelOpen) return renderParam(field)
            return (
              <div key={field.key} {...stylex.props(styles.field)}>
                {renderBaseURLTestControls()}
              </div>
            )
          })}
        {unified && headerActionsTarget
          ? createPortal(
              <>
                {groupConnectionSettings}
                {switchRow}
              </>,
              headerActionsTarget,
            )
          : !connectionPanelOpen && switchRow}
      </div>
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
  onTemporaryCredentialChange(value: string): void
  onTestBaseURLWithTemporaryKey(): void
}) {
  const t = useT()
  return (
    <div {...stylex.props(styles.temporaryKeyPanel)}>
      <h4 {...stylex.props(styles.temporaryKeyTitle)}>
        {t('group.settings.baseURLHint.temporaryKeyTitle')}
      </h4>
      <p {...stylex.props(styles.hint)}>{t('group.settings.baseURLHint.temporaryKeyHelp')}</p>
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
    </div>
  )
}
