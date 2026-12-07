import * as stylex from '@stylexjs/stylex'
import { Field, TextArea } from '@astryxdesign/core'

import type { ChannelDto } from '@shared/control/resources/channels'
import { readSingleCredential } from './single-credential-input'

import { useT } from '../../app/i18n'
import { InlineNotice } from '../../components/InlineNotice'
import { monoInputStyle } from '../../components/mono-input-style'

const styles = stylex.create({
  entry: {
    display: 'grid',
    gap: 0,
    minWidth: 0,
    borderBottomWidth: '1px',
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingTop: '22px',
    paddingBottom: 'var(--space-6)',
  },
  entryCompact: {
    borderBottomWidth: 0,
    paddingTop: 0,
    paddingBottom: 0,
  },
  header: {
    marginBottom: 'var(--space-3)',
  },
  heading: {
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
    letterSpacing: '-0.01em',
  },
  headerDescription: {
    margin: 0,
    marginTop: '3px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
  },
  control: {
    minHeight: '80px',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-meta)',
    lineHeight: 1.65,
  },
  textareaSingleLine: {
    width: '100%',
    minHeight: '44px',
    height: '44px',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-text)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-meta)',
    lineHeight: '24px',
    paddingBlock: '9px',
    paddingInline: '10px',
    resize: 'none',
  },
  counters: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: '8px',
    minHeight: '27px',
    marginTop: '14px',
  },
  countersEmpty: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
  },
  pill: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '5px',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingBlock: '4px',
    paddingInline: '10px',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  pillValue: {
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-meta)',
    fontWeight: 640,
  },
  format: {
    marginTop: '12px',
  },
  warning: {
    marginTop: '14px',
  },
})

export interface CredentialTextareaProps {
  value: string
  channel?: ChannelDto | null
  disabled?: boolean
  showHeaderDescription?: boolean
  storageDescription?: string

  hideHeader?: boolean
  compact?: boolean
  rows?: number
  onChange(value: string): void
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
  const title = structured ? t('import.credentials.structuredTitle') : t('import.credentials.title')
  const description = structured
    ? t('import.credentials.structuredDescription')
    : t('import.credentials.description')
  const label = structured ? t('import.credentials.structuredLabel') : t('import.credentials.label')
  const placeholder = (() => {
    switch (channel?.channel_id) {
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
  })()
  const fieldSummary =
    channel?.credential_fields.map(({ label: fieldLabel }) => fieldLabel).join(' · ') ?? ''
  const error = inputError && inputError !== 'required' ? t(`import.credentials.${inputError}`) : ''
  // Only the metrics worth a second look become pills; a likely-AccessKey
  // count already gets its own warning banner below, so it is not repeated
  // here.

  return (
    <section
      {...stylex.props(styles.entry, compact && styles.entryCompact)}
      aria-labelledby={hideHeader ? undefined : 'channel-credentials-heading'}
      aria-label={hideHeader ? title : undefined}
    >
      {!hideHeader && (
        <header {...stylex.props(styles.header)}>
          <h2 id="channel-credentials-heading" {...stylex.props(styles.heading)}>
            {title}
          </h2>
          {showHeaderDescription && (
            <p {...stylex.props(styles.headerDescription)}>{description}</p>
          )}
        </header>
      )}

      {structured ? (
        <TextArea
          id="channel-credentials"
          label={label}
          description={storageDescription ?? (hideHeader ? description : undefined)}
          isRequired
          isDisabled={disabled}
          status={error ? { type: 'error', message: error } : undefined}
          rows={rows}
          value={value}
          autoComplete="off"
          autoCapitalize="none"
          hasSpellCheck={false}
          placeholder={placeholder}
          width="100%"
          controlXstyle={styles.control}
          controlStyle={monoInputStyle}
          onChange={(next) => onChange(next)}
        />
      ) : (
        <Field
          label={label}
          inputID="channel-credentials"
          description={storageDescription ?? (hideHeader ? description : undefined)}
          descriptionID={storageDescription || hideHeader ? 'channel-credentials-desc' : undefined}
          isRequired
          status={
            error
              ? { type: 'error', message: error, messageID: 'channel-credentials-status' }
              : undefined
          }
        >
          <textarea
            id="channel-credentials"
            {...stylex.props(styles.textareaSingleLine)}
            rows={rows}
            value={value}
            disabled={disabled}
            aria-required="true"
            aria-invalid={error ? true : undefined}
            aria-describedby={
              [
                storageDescription || hideHeader ? 'channel-credentials-desc' : '',
                error ? 'channel-credentials-status' : '',
              ]
                .filter(Boolean)
                .join(' ') || undefined
            }
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
            placeholder={placeholder}
            onChange={(event) => onChange(event.target.value)}
          />
        </Field>
      )}

      {structured && fieldSummary && (
        <div {...stylex.props(styles.format)}>
          <InlineNotice tone="neutral" appearance="hint">
            {t('import.credentials.structuredHint', { fields: fieldSummary })}
          </InlineNotice>
        </div>
      )}

      {credential !== null && /^sk-gl-/iu.test(credential) && (
        <div {...stylex.props(styles.warning)}>
          <InlineNotice tone="warning" appearance="hint">
            {t('import.credentials.accessKeyWarning', { count: 1 })}
          </InlineNotice>
        </div>
      )}
    </section>
  )
}
