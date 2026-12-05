import { Button, Switch, TextInput } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'

import { type ReactNode } from 'react'
import { createPortal } from 'react-dom'

import type { ChannelParamsDto } from '@shared/control/types'
import type { ChannelDto, ChannelFieldDto } from '@shared/control/resources/channels'
import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'

import { useT } from '../../../app/i18n'
import { BaseURLSuggestionNotice } from '../../import/BaseURLSuggestionNotice'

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
  siteAccessSummary,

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
  siteAccessSummary?: ReactNode

  onParamChange(key: string, value: string | null): void
  onChannelSelect(channel: ChannelDto): void
  onChannelsRetry(): void
  onNameChange(value: string): void

  onSetEnabled(value: boolean): void
}) {
  const t = useT()
  // Summary content is supplied through a scoped portal ref from the group tab.
  const temporaryKeyId = `${section === 'general' && connectionPanelOpen ? 'settings-connection-panel' : 'settings-general'}-temporary-key`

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
            aria-expanded={temporaryKeyOpen}
            aria-controls={temporaryKeyId}
            isDisabled={pending || paramsDisabled || baseURLTestPending}
            onClick={() => onTemporaryKeyOpenChange(!temporaryKeyOpen)}
          />
        </div>
        <TemporaryKeyControls
          temporaryKeyOpen={temporaryKeyOpen}
          temporaryKeyId={temporaryKeyId}
          temporaryCredential={temporaryCredential}
          pending={pending}
          paramsDisabled={paramsDisabled}
          baseURLTestPending={baseURLTestPending}
          baseURLTestHint={baseURLTestHint}
          onTemporaryCredentialChange={onTemporaryCredentialChange}
          onTestBaseURLWithTemporaryKey={onTestBaseURLWithTemporaryKey}
        />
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
        <span {...stylex.props(styles.fieldLabel)}>{label}</span>
        <TextInput
          label={label}
          isLabelHidden
          type="text"
          value={params[field.key] ?? ''}
          isDisabled={pending || paramsDisabled}
          isRequired={field.required}
          status={error ? { type: 'error', message: error } : undefined}
          description={
            !compact && error === undefined && field.input_kind === 'url'
              ? parameterHelp(field)
              : undefined
          }
          onChange={(value) => updateParam(field, value)}
          controlXstyle={styles.mono}
        />
        {!compact && field.key === 'base_url' && renderBaseURLTestControls()}
      </div>
    )
  }

  function renderChannelField(compact = false) {
    return (
      <div {...stylex.props(styles.field, compact && styles.channelField)}>
        <label {...stylex.props(styles.fieldLabel)} htmlFor="settings-channel">
          {t('group.settings.base.channel')}
        </label>
        <select
          id="settings-channel"
          {...stylex.props(styles.channelSelect)}
          value={channelId}
          disabled={pending || (channels.length === 0 && (channelsLoading || channelsError))}
          aria-describedby={compact ? undefined : 'settings-channel-help'}
          onChange={(event) => {
            const channel = channels.find((item) => item.channel_id === event.target.value)
            if (channel) onChannelSelect(channel)
          }}
        >
          {!selectedChannel && <option value={channelId}>{channelId}</option>}
          {channels.map((channel) => (
            <option key={channel.channel_id} value={channel.channel_id}>
              {channel.name}
            </option>
          ))}
        </select>
        {!compact && (
          <small id="settings-channel-help" {...stylex.props(styles.fieldHint)}>
            {t('group.settings.base.channelHelp')}
          </small>
        )}
        {channelsLoading && <small role="status">{t('import.presets.loading')}</small>}
        {channelsError && channels.length === 0 && (
          <div role="alert">
            {t('import.presets.loadFailed')}{' '}
            <button type="button" onClick={onChannelsRetry}>
              {t('common.retry')}
            </button>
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
      {(showTitle || showDescription) && (
        <header>
          {showTitle && (
            <h3 {...stylex.props(styles.sectionHeading)}>{t('group.settings.sections.general')}</h3>
          )}
          {showDescription && (
            <p {...stylex.props(styles.sectionDescription)}>
              {t('group.settings.base.description')}
            </p>
          )}
        </header>
      )}
      <div {...stylex.props(styles.grid)}>
        {!connectionPanelOpen && (
          <div {...stylex.props(styles.nameRow, unified && styles.unifiedNameRow)}>
            <div {...stylex.props(styles.field)}>
              <span {...stylex.props(styles.fieldLabel)}>{t('group.settings.base.name')}</span>
              <TextInput
                label={t('group.settings.base.name')}
                isLabelHidden
                value={name}
                isDisabled={pending}
                status={nameError !== '' ? { type: 'error', message: nameError } : undefined}
                onChange={onNameChange}
              />
            </div>
            {hideConnectionFields &&
              paramFields.filter((field) => field.key === 'base_url').map((field) => renderParam(field, true))}
            {hideConnectionFields && renderChannelField(true)}
          </div>
        )}
        {unified && siteAccessSummary && (
          <span {...stylex.props(styles.nameRowSummary)}>{siteAccessSummary}</span>
        )}
        {siteAccessFields}

        {!hideConnectionFields && paramFields.map((field) => {
          if (field.key !== 'base_url' || !connectionPanelOpen) return renderParam(field)
          return <div key={field.key} {...stylex.props(styles.field)}>{renderBaseURLTestControls()}</div>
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

function TemporaryKeyControls({ temporaryKeyOpen, temporaryKeyId, temporaryCredential, pending, paramsDisabled, baseURLTestPending, baseURLTestHint, onTemporaryCredentialChange, onTestBaseURLWithTemporaryKey }: {
  temporaryKeyOpen: boolean
  temporaryKeyId: string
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
      <>
        {temporaryKeyOpen && (
          <div id={temporaryKeyId} {...stylex.props(styles.temporaryKeyPanel)}>
            <h4 {...stylex.props(styles.temporaryKeyTitle)}>
              {t('group.settings.baseURLHint.temporaryKeyTitle')}
            </h4>
            <p {...stylex.props(styles.hint)}>
              {t('group.settings.baseURLHint.temporaryKeyHelp')}
            </p>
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
        )}
      </>
    )
  }

const styles = stylex.create({
  section: {
    display: 'grid',
    gap: 'var(--space-2)',
    scrollMarginTop: '76px',
  },
  sectionHeading: {
    margin: 0,
    fontSize: 'var(--text-body)',
    fontWeight: 650,
  },
  panelSection: {
    borderTopWidth: 0,
    paddingTop: 0,
  },
  nameRowSummary: {
    gridColumn: '1 / -1',
    justifySelf: { default: 'end', '@media (max-width: 800px)': 'start' },
    minWidth: 0,
  },
  sectionDescription: {
    maxWidth: '580px',
    marginTop: '3px',
    marginBottom: 0,
    marginLeft: 0,
    marginRight: 0,
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
  },
  grid: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 45fr) minmax(0, 55fr)',
      '@media (max-width: 1100px)': 'repeat(2, minmax(0, 1fr))',
      '@media (max-width: 800px)': '1fr',
    },
    gap: 'var(--space-2) var(--space-3)',
  },
  nameRow: {
    minWidth: 0,
  },
  unifiedNameRow: {
    gridColumn: '1 / -1',
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 44fr) minmax(0, 31fr) minmax(0, 25fr)',
      '@media (max-width: 800px)': 'minmax(0, 1fr)',
    },
    columnGap: 'var(--space-3)',
    rowGap: 'var(--space-2)',
    alignItems: 'start',
  },
  channelField: {
    gridColumn: { default: '3', '@media (max-width: 800px)': '1' },
  },

  field: {
    display: 'grid',
    alignContent: 'start',
    gap: 'var(--space-1)',
  },
  fieldLabel: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    fontWeight: 560,
  },
  fieldHint: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    lineHeight: 'var(--line-normal)',
  },
  hint: {
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  warning: {
    margin: 0,
    color: 'var(--color-warning)',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
  error: {
    margin: 0,
    color: 'var(--color-danger)',
    fontSize: 'var(--text-meta)',
    lineHeight: 'var(--line-normal)',
  },
  testRow: {
    display: 'flex',
    flexWrap: 'wrap',
    minWidth: 0,
    alignItems: 'center',
    gap: 'var(--space-1)',
  },
  temporaryKeyPanel: {
    display: 'grid',
    gap: 'var(--space-1)',
    padding: 'var(--space-2)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
  },
  temporaryKeyTitle: {
    margin: 0,
    color: 'var(--color-text)',
    fontSize: 'var(--text-sm)',
    fontWeight: 600,
  },
  suggestion: {
    marginTop: 'var(--space-1)',
  },
  channelSelect: {
    width: '100%',
    minWidth: 0,
    minHeight: { default: 'var(--control-sm)', '@media (max-width: 680px)': 'var(--touch-target)' },
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-text)',
    paddingInline: 'var(--space-2)',
    font: 'inherit',
  },
  mono: {
    fontFamily: 'var(--font-mono)',
  },
  providerRow: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'flex-start',
    gap: 'var(--space-1)',
  },
  providerInput: {
    flex: '1 1 0',
    minWidth: 0,
  },
  providerLink: {
    display: 'inline-flex',
    flexShrink: 0,
    width: 'var(--touch-target)',
    height: 'var(--touch-target)',
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 'var(--radius-tag)',
    color: { default: 'var(--color-text-muted)', ':hover': 'var(--color-action)' },
    backgroundColor: { default: 'transparent', ':hover': 'var(--color-surface-sunken)' },
  },
  switchRow: {
    display: 'flex',
    minHeight: 'var(--control-sm)',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    paddingTop: 0,
    paddingBottom: 0,
    paddingLeft: '2px',
    paddingRight: '2px',
  },
  switchCopy: {
    display: 'grid',
  },
  switchTitle: {
    fontSize: '12.5px',
  },
  switchHint: {
    color: 'var(--color-text-faint)',
    fontSize: '11px',
  },
})
