import {
  Collapsible,
  Field,
  Grid,
  Heading,
  Selector,
  Stack,
  StackItem,
  Text,
  TextInput,
} from '@astryxdesign/core'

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
    <Stack direction="vertical" gap={3}>
      {channel?.channel_id === 'multi_protocol' && (
        <Text as="p" type="supporting" color="secondary" display="block">
          {t('import.presets.followClientProtocolHelp')}
        </Text>
      )}

      <Grid columns={{ minWidth: 240 }} gap={3} align="start">
        <TextInput
          value={name}
          isDisabled={disabled}
          autoComplete="off"
          placeholder={t('import.connection.namePlaceholder')}
          label={t('import.connection.name')}
          isOptional
          onChange={onNameChange}
        />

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

        {channel !== null &&
          channel.param_fields.map((param) => (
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
      </Grid>

      <Stack as="section" direction="vertical" gap={2} aria-labelledby="import-site-access">
        <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
          <Heading level={3} id="import-site-access">
            {t('siteAccess.title')}
          </Heading>
          <Text as="span" type="supporting" color="secondary">
            {extractSiteRootUrl(providerUrl)
              ? `${t('siteAccess.root')} ${extractSiteRootUrl(providerUrl)}`
              : t('siteAccess.missingRoot')}
          </Text>
        </Stack>
        <Grid columns={{ minWidth: 240 }} gap={2}>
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
        </Grid>
      </Stack>

      {channel && (
        <Collapsible
          defaultIsOpen={proxy.mode !== 'inherit' || Boolean(proxyError)}
          chevronPosition="start"
          trigger={
            <Text as="span" type="supporting" color="secondary">
              {t('import.connection.moreOptions')}
            </Text>
          }
        >
          <Stack direction="vertical" paddingBlock={2}>
            <ImportProxyField
              proxySupported={proxySupported}
              proxy={proxy}
              proxyError={proxyError}
              disabled={disabled}
              t={t}
              onProxyChange={onProxyChange}
            />
          </Stack>
        </Collapsible>
      )}
    </Stack>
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
      <Stack direction="vertical" gap={2}>
        <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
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
            <StackItem size="fill">
              <TextInput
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
            </StackItem>
          )}
        </Stack>
        {proxyDisabledReason !== undefined && (
          <Text as="p" type="supporting" color="secondary" display="block">
            {proxyDisabledReason}
          </Text>
        )}
      </Stack>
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
    <Stack direction="vertical" gap={1}>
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
        <Text as="p" type="supporting" color="secondary" display="block" data-gptload-mono>
          {baseURLPreview(channel, params, t)}
        </Text>
      )}
      {isBaseURL && baseURLSuggestion !== null && (
        <BaseURLSuggestionNotice
          suggestion={baseURLSuggestion}
          currentBaseURL={params.base_url ?? ''}
          disabled={disabled}
          onApply={onApplyBaseURLSuggestion}
        />
      )}
    </Stack>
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
