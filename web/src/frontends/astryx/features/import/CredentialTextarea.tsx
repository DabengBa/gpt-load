import { Divider, Heading, Stack, Text, TextArea } from '@astryxdesign/core'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { MessageId } from '@shared/i18n/message-ids'
import { readSingleCredential } from './single-credential-input'

import { useT, type TValues } from '../../app/i18n'
import { InlineNotice } from '../../components/InlineNotice'
import { monoInputStyle } from '../../components/mono-input-style'

export interface CredentialTextareaProps {
  value: string
  channel?: ChannelDto | null
  disabled?: boolean
  showHeaderDescription?: boolean
  storageDescription?: string

  hideHeader?: boolean
  compact?: boolean
  rows?: number
  onChange: (value: string) => void
}

export function CredentialTextarea({
  value,
  channel = null,
  disabled = false,
  showHeaderDescription = true,
  storageDescription,

  hideHeader = false,
  compact = false,
  rows = 6,
  onChange,
}: CredentialTextareaProps) {
  const t = useT()
  const { credential, error: inputError } = readSingleCredential(value)
  const structured =
    channel !== null &&
    channel !== undefined &&
    (channel.credential_fields.length !== 1 || channel.credential_fields[0]?.key !== 'api_key')
  const fieldSummary =
    channel?.credential_fields.map(({ label: fieldLabel }) => fieldLabel).join(' · ') ?? ''
  const error = inputError && inputError !== 'required' ? t(`import.credentials.${inputError}`) : ''

  return (
    <CredentialTextareaView
      structured={structured}
      title={structured ? t('import.credentials.structuredTitle') : t('import.credentials.title')}
      description={
        structured
          ? t('import.credentials.structuredDescription')
          : t('import.credentials.description')
      }
      label={structured ? t('import.credentials.structuredLabel') : t('import.credentials.label')}
      placeholder={credentialPlaceholder(channel?.channel_id, t)}
      fieldSummary={fieldSummary}
      error={error}
      credential={credential}
      value={value}
      disabled={disabled}
      showHeaderDescription={showHeaderDescription}
      storageDescription={storageDescription}
      hideHeader={hideHeader}
      compact={compact}
      rows={rows}
      t={t}
      onChange={onChange}
    />
  )
}

type Translate = (id: MessageId, values?: TValues) => string

function credentialPlaceholder(
  channelID: ChannelDto['channel_id'] | undefined,
  t: Translate,
): string {
  switch (channelID) {
    case 'azure_openai':
      return t('import.credentials.placeholders.azure', {
        example: '{"api_key":"..."}',
        exampleAlt: '{"client_id":"...","client_secret":"...","tenant_id":"..."}',
      })
    case 'aws_bedrock':
      return t('import.credentials.placeholders.bedrock', {
        example: '{"api_key":"..."}',
        exampleAlt: '{"access_key":"...","secret_key":"..."}',
      })
    case 'google_vertex':
      return t('import.credentials.placeholders.vertex', {
        example: '{"service_account_json":"..."}',
      })
    default:
      return t('import.credentials.placeholder')
  }
}

function CredentialTextareaView({
  structured,
  title,
  description,
  label,
  placeholder,
  fieldSummary,
  error,
  credential,
  value,
  disabled,
  showHeaderDescription,
  storageDescription,
  hideHeader,
  compact,
  rows,
  t,
  onChange,
}: {
  structured: boolean
  title: string
  description: string
  label: string
  placeholder: string
  fieldSummary: string
  error: string
  credential: string | null
  value: string
  disabled: boolean
  showHeaderDescription: boolean
  storageDescription?: string
  hideHeader: boolean
  compact: boolean
  rows: number
  t: Translate
  onChange: (value: string) => void
}) {
  return (
    <Stack
      as="section"
      direction="vertical"
      gap={3}
      paddingBlock={compact ? 0 : 4}
      aria-labelledby={hideHeader ? undefined : 'channel-credentials-heading'}
      aria-label={hideHeader ? title : undefined}
    >
      {!hideHeader && (
        <CredentialTextareaHeader
          title={title}
          description={description}
          show={showHeaderDescription}
        />
      )}

      <CredentialTextareaControlSection
        label={label}
        placeholder={placeholder}
        storageDescription={storageDescription}
        hideHeader={hideHeader}
        description={description}
        error={error}
        value={value}
        disabled={disabled}
        rows={rows}
        onChange={onChange}
      />

      {structured && fieldSummary && (
        <InlineNotice tone="neutral" appearance="hint">
          {t('import.credentials.structuredHint', { fields: fieldSummary })}
        </InlineNotice>
      )}

      {credential !== null && /^sk-gl-/iu.test(credential) && (
        <InlineNotice tone="warning" appearance="hint">
          {t('import.credentials.accessKeyWarning', { count: 1 })}
        </InlineNotice>
      )}

      {!compact && <Divider />}
    </Stack>
  )
}

function CredentialTextareaHeader({
  title,
  description,
  show,
}: {
  title: string
  description: string
  show: boolean
}) {
  return (
    <Stack as="header" direction="vertical" gap={1}>
      <Heading level={2} id="channel-credentials-heading">
        {title}
      </Heading>
      {show && (
        <Text as="p" type="supporting" color="secondary" display="block">
          {description}
        </Text>
      )}
    </Stack>
  )
}

function CredentialTextareaControlSection({
  label,
  placeholder,
  storageDescription,
  hideHeader,
  description,
  error,
  value,
  disabled,
  rows,
  onChange,
}: {
  label: string
  placeholder: string
  storageDescription?: string
  hideHeader: boolean
  description: string
  error: string
  value: string
  disabled: boolean
  rows: number
  onChange: (value: string) => void
}) {
  const controlDescription = storageDescription ?? (hideHeader ? description : undefined)
  const status = error ? ({ type: 'error', message: error } as const) : undefined

  return (
    <TextArea
      id="channel-credentials"
      label={label}
      description={controlDescription}
      isRequired
      isDisabled={disabled}
      status={status}
      rows={rows}
      value={value}
      autoComplete="off"
      autoCapitalize="none"
      hasSpellCheck={false}
      placeholder={placeholder}
      width="100%"
      controlStyle={monoInputStyle}
      onChange={(next) => onChange(next)}
    />
  )
}
