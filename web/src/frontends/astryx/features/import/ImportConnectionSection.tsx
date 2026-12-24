import { Collapsible, Field, Selector, TextInput, Heading, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'
import { proxyMutation } from '@shared/control/resources/proxy'
import type { ProxyConfiguredMode } from '@shared/control/types'

import {
  hasGatewayBaseURLVersionSuffix,
  hasUpstreamBaseURLVersionMismatch,
  isValidUpstreamBaseURL,
  previewModelListRequestURL,
} from '@shared/lib/upstream-base-url'
import {
  extractSiteRootUrl,
  isValidProviderUrlForWrite,
} from '@shared/domain/groups/settings/group-settings-patch'
import type { ImportProxyDraft } from '@shared/domain/import/model-draft'

import { useT } from '../../app/i18n'
import type { TValues } from '../../app/i18n'
import type { MessageId } from '@shared/i18n/message-ids'
import { BaseURLSuggestionNotice } from './BaseURLSuggestionNotice'
import { monoInputStyle } from '../../components/mono-input-style'

const styles = stylex.create({
  root: {
    minWidth: 0,
    marginTop: '8px',
  },
  fields: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'repeat(3, minmax(0, 1fr))',
      '@media (max-width: 1100px)': 'minmax(220px, 0.8fr) minmax(0, 1.2fr)',
      '@media (max-width: 860px)': 'minmax(0, 1fr)',
    },
    alignItems: { default: 'end', '@media (max-width: 1100px)': 'start' },
    gap: '8px 14px',
  },
  siteHeading: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    flexWrap: 'wrap',
    marginBottom: 'var(--space-2)',
  },
  siteRoot: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  siteGrid: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'repeat(2, minmax(0, 1fr))',
      '@media (max-width: 680px)': 'minmax(0, 1fr)',
    },
    gap: 'var(--space-2)',
  },
  params: {
    display: { default: 'contents', '@media (max-width: 1100px)': 'grid' },
    gridColumn: '1 / -1',
    gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 280px), 1fr))',
    gap: '8px 14px',
  },
  fullWidth: {
    gridColumn: { default: '1 / -1', '@media (max-width: 860px)': 'auto' },
    minWidth: 0,
  },
  minWidth: {
    minWidth: 0,
  },
  moreDetails: {
    gridColumn: { default: '1 / -1', '@media (max-width: 860px)': 'auto' },
    minWidth: 0,
  },
  moreSummary: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-1)',
    color: 'var(--color-text-muted)',
    cursor: 'pointer',
    fontSize: 'var(--text-sm)',
    fontWeight: 560,
    userSelect: 'none',
    listStyle: 'none',
  },
  moreBody: {
    marginTop: '8px',
  },

  proxyControls: {
    display: 'flex',
    minWidth: 0,
    alignItems: { default: 'center', '@media (max-width: 860px)': 'stretch' },
    flexDirection: { default: 'row', '@media (max-width: 860px)': 'column' },
    gap: 'var(--space-2)',
  },
  proxyInput: {
    flexGrow: 1,
    flexShrink: 1,
    flexBasis: 'auto',
    minWidth: 0,
  },
  disabledReason: {
    margin: 0,
    marginTop: '4px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
  },
  suggestion: {
    marginTop: '6px',
  },
  preview: {
    margin: 0,
    marginTop: '4px',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
})

export interface ImportConnectionSectionProps {
  channel: ChannelDto | null
  name: string
  providerUrl: string
  siteUserId: string
  siteAccessToken: string

  params: Record<string, string>
  proxy: ImportProxyDraft
  paramErrors: Readonly<Record<string, string>>
  baseURLSuggestion: ModelDiscoveryBaseURLSuggestion | null

  disabled?: boolean
  onNameChange: (value: string) => void
  onProviderUrlChange: (value: string) => void
  onSiteUserIdChange: (value: string) => void
  onSiteAccessTokenChange: (value: string) => void

  onParamChange: (key: string, value: string) => void
  onProxyChange: (value: ImportProxyDraft) => void
  onApplyBaseURLSuggestion: (baseURL: string) => void

  onParamBlur: (key: string) => void
}

export function ImportConnectionSection({
  channel,
  name,
  providerUrl,
  siteUserId,
  siteAccessToken,

  params,
  proxy,
  paramErrors,
  baseURLSuggestion,

  disabled = false,
  onNameChange,
  onProviderUrlChange,
  onSiteUserIdChange,
  onSiteAccessTokenChange,

  onParamChange,
  onProxyChange,
  onApplyBaseURLSuggestion,

  onParamBlur,
}: ImportConnectionSectionProps) {
  const t = useT()
  const proxySupported = channel?.capabilities.outbound_proxy === true
  const proxyError = importProxyError(proxySupported, proxy.mode, proxy.url, t)

  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.root}>
      {channel?.channel_id === 'multi_protocol' && (
        <Text as="p" display="block" xstyle={styles.disabledReason}>
          {t('import.presets.followClientProtocolHelp')}
        </Text>
      )}
      <Text as="div" type="inherit" display="block" xstyle={styles.fields}>
        <Text as="div" type="inherit" display="block" xstyle={styles.minWidth}>
          <TextInput
            value={name}
            isDisabled={disabled}
            autoComplete="off"
            placeholder={t('import.connection.namePlaceholder')}
            label={t('import.connection.name')}
            isOptional
            onChange={onNameChange}
          />
        </Text>

        <Text as="div" type="inherit" display="block" xstyle={styles.minWidth}>
          <TextInput
            label={t('group.settings.base.providerUrl')}
            isOptional
            controlStyle={monoInputStyle}
            value={providerUrl}
            {...{ inputMode: 'url' as const, autoCapitalize: 'none' }}
            isDisabled={disabled}
            autoComplete="off"
            hasAutoCorrect={false}
            hasSpellCheck={false}
            placeholder="https://"
            status={
              providerUrl.trim() && !isValidProviderUrlForWrite(providerUrl)
                ? { type: 'error', message: t('group.settings.base.providerUrlError') }
                : undefined
            }
            onChange={onProviderUrlChange}
          />
        </Text>

        {channel !== null && channel.param_fields.length > 0 && (
          <Text as="div" type="inherit" display="block" xstyle={styles.params}>
            {channel.param_fields.map((param) => (
              <ImportParamField
                key={param.key}
                channel={channel}
                param={param}
                params={params}
                paramError={paramErrors[param.key] ?? ''}
                baseURLSuggestion={baseURLSuggestion}
                disabled={disabled}
                t={t}
                onParamChange={onParamChange}
                onParamBlur={onParamBlur}
                onApplyBaseURLSuggestion={onApplyBaseURLSuggestion}
              />
            ))}
          </Text>
        )}

        <section {...stylex.props(styles.fullWidth)} aria-labelledby="import-site-access">
          <Text as="div" type="inherit" display="block" xstyle={styles.siteHeading}>
            <Heading level={3} id="import-site-access">
              {t('siteAccess.title')}
            </Heading>
            <Text as="span" type="inherit" xstyle={styles.siteRoot}>
              {extractSiteRootUrl(providerUrl)
                ? `${t('siteAccess.root')} ${extractSiteRootUrl(providerUrl)}`
                : t('siteAccess.missingRoot')}
            </Text>
          </Text>
          <Text as="div" type="inherit" display="block" xstyle={styles.siteGrid}>
            <TextInput
              label={t('siteAccess.userId')}
              value={siteUserId}
              isDisabled={disabled}
              onChange={onSiteUserIdChange}
            />
            <TextInput
              label={t('siteAccess.token')}
              type="password"
              autoComplete="new-password"
              value={siteAccessToken}
              isDisabled={disabled}
              onChange={onSiteAccessTokenChange}
            />
          </Text>
        </section>

        {channel && (
          <Collapsible
            defaultIsOpen={proxy.mode !== 'inherit' || Boolean(proxyError)}
            chevronPosition="start"
            trigger={
              <Text as="span" type="inherit" xstyle={styles.moreSummary}>
                {t('import.connection.moreOptions')}
              </Text>
            }
            xstyle={styles.moreDetails}
          >
            <Text as="div" type="inherit" display="block" xstyle={styles.moreBody}>
              <ImportProxyField
                proxySupported={proxySupported}
                proxy={proxy}
                proxyError={proxyError}
                disabled={disabled}
                t={t}
                onProxyChange={onProxyChange}
              />
            </Text>
          </Collapsible>
        )}
      </Text>
    </Text>
  )
}

type Translate = (id: MessageId, values?: TValues) => string

function importProxyError(
  proxySupported: boolean,
  mode: ProxyConfiguredMode,
  url: string,
  t: Translate,
): string | undefined {
  return proxySupported && mode === 'custom' && proxyMutation(mode, url) === undefined
    ? t('common.proxy.invalid')
    : undefined
}

function ImportProxyField({
  proxySupported,
  proxy,
  proxyError,
  disabled,
  t,
  onProxyChange,
}: {
  proxySupported: boolean
  proxy: ImportProxyDraft
  proxyError: string | undefined
  disabled: boolean
  t: Translate
  onProxyChange: (value: ImportProxyDraft) => void
}) {
  const proxyDescription =
    !proxySupported || proxy.mode === 'custom' ? undefined : t(`common.proxy.help.${proxy.mode}`)
  const proxyDisabledReason = !proxySupported ? t('common.proxy.unsupportedHelp') : undefined
  const proxyModeOptions = [
    { value: 'inherit', label: t('common.proxy.inherit.group') },
    { value: 'direct', label: t('common.proxy.mode.direct') },
    { value: 'custom', label: t('common.proxy.mode.custom') },
  ]

  function updateProxyMode(value: string): void {
    if (value !== 'inherit' && value !== 'direct' && value !== 'custom') return
    onProxyChange({ mode: value as ProxyConfiguredMode, url: '' })
  }

  function updateProxyURL(value: string): void {
    if (proxy.mode !== 'custom') return
    onProxyChange({ mode: 'custom', url: value })
  }

  return (
    <Field
      label={t('common.proxy.title')}
      description={proxyDescription}
      inputID="import-group-proxy-mode"
      status={proxyError ? { type: 'error', message: proxyError } : undefined}
    >
      <Text as="div" type="inherit" display="block">
        <Text as="div" type="inherit" display="block" xstyle={styles.proxyControls}>
          <Selector
            id="import-group-proxy-mode"
            label={t('common.proxy.modeLabel')}
            isLabelHidden
            options={proxyModeOptions}
            size="sm"
            value={proxySupported ? proxy.mode : 'inherit'}
            isDisabled={disabled || !proxySupported}
            onChange={updateProxyMode}
          />
          {proxySupported && proxy.mode === 'custom' && (
            <TextInput
              controlXstyle={styles.proxyInput}
              controlStyle={monoInputStyle}
              value={proxy.url}
              label={t('common.proxy.urlLabel')}
              isLabelHidden
              placeholder={t('common.proxy.placeholder')}
              size="sm"
              autoComplete="off"
              hasAutoCorrect={false}
              hasSpellCheck={false}
              isDisabled={disabled}
              status={proxyError ? { type: 'error', message: proxyError } : undefined}
              statusVariant="tooltip"
              onChange={updateProxyURL}
            />
          )}
        </Text>
        {proxyDisabledReason !== undefined && (
          <Text as="p" display="block" xstyle={styles.disabledReason}>
            {proxyDisabledReason}
          </Text>
        )}
      </Text>
    </Field>
  )
}

function ImportParamField({
  channel,
  param,
  params,
  paramError,
  baseURLSuggestion,
  disabled,
  t,
  onParamChange,
  onParamBlur,
  onApplyBaseURLSuggestion,
}: {
  channel: ChannelDto
  param: ChannelDto['param_fields'][number]
  params: Record<string, string>
  paramError: string
  baseURLSuggestion: ModelDiscoveryBaseURLSuggestion | null
  disabled: boolean
  t: Translate
  onParamChange: (key: string, value: string) => void
  onParamBlur: (key: string) => void
  onApplyBaseURLSuggestion: (baseURL: string) => void
}) {
  const isBaseURL = param.key === 'base_url'
  const versionWarning = isBaseURL ? baseURLVersionWarning(channel, params, t) : undefined

  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.minWidth}>
      <TextInput
        label={isBaseURL ? t('import.connection.url') : param.label}
        description={isBaseURL ? baseURLDescription(channel, t) : undefined}
        controlStyle={param.input_kind === 'url' ? monoInputStyle : undefined}
        value={params[param.key] ?? ''}
        {...{
          inputMode: param.input_kind === 'url' ? ('url' as const) : ('text' as const),
          autoCapitalize: 'none',
        }}
        isDisabled={disabled}
        autoComplete="off"
        hasAutoCorrect={false}
        hasSpellCheck={false}
        placeholder={
          param.input_kind === 'url' ? channel.default_base_url || 'https://' : undefined
        }
        onChange={(value) => onParamChange(param.key, value)}
        onBlur={() => onParamBlur(param.key)}
        isRequired={param.required}
        status={
          paramError
            ? { type: 'error', message: paramError }
            : versionWarning
              ? { type: 'warning', message: versionWarning }
              : undefined
        }
      />
      {isBaseURL && (
        <Text as="p" display="block" xstyle={styles.preview} data-gptload-mono>
          {baseURLPreview(channel, params, t)}
        </Text>
      )}
      {isBaseURL && baseURLSuggestion !== null && (
        <Text as="div" type="inherit" display="block" xstyle={styles.suggestion}>
          <BaseURLSuggestionNotice
            suggestion={baseURLSuggestion}
            currentBaseURL={params.base_url ?? ''}
            disabled={disabled}
            onApply={onApplyBaseURLSuggestion}
          />
        </Text>
      )}
    </Text>
  )
}

function baseURLDescription(channel: ChannelDto, t: Translate): string {
  switch (channel.channel_id) {
    case 'multi_protocol':
      return t('import.connection.multiProtocolUrlDescription')
    case 'gpt_load':
      return t('import.connection.gptLoadUrlDescription')
    case 'newapi':
      return t('import.connection.newApiUrlDescription')
    case 'cliproxyapi':
      return t('import.connection.cpaUrlDescription')
    case 'sub2api':
      return t('import.connection.sub2ApiUrlDescription')
    case 'openai_compatible':
      return t('import.connection.compatibleUrlDescription')
  }
  if (!channel.default_base_url) return t('import.connection.urlDescription')
  return t('import.connection.urlDescriptionWithDefault', {
    url: channel.default_base_url,
  })
}

function baseURLVersionWarning(channel: ChannelDto, params: Record<string, string>, t: Translate) {
  const value = params.base_url?.trim() ?? ''
  if (!value || !isValidUpstreamBaseURL(value)) return undefined
  if (hasGatewayBaseURLVersionSuffix(channel.channel_id, value)) {
    return t('import.connection.multiProtocolVersionWarning')
  }
  if (!channel.default_base_url) return undefined
  return hasUpstreamBaseURLVersionMismatch(channel.default_base_url, value)
    ? t('import.connection.urlVersionWarning')
    : undefined
}

function baseURLPreview(channel: ChannelDto, params: Record<string, string>, t: Translate): string {
  const url = previewModelListRequestURL({
    channelId: channel.channel_id,
    baseURL: params.base_url ?? '',
    defaultBaseURL: channel.default_base_url,
  })
  return url === null
    ? t('import.connection.modelListPreviewPending')
    : t('import.connection.modelListPreview', { url })
}
