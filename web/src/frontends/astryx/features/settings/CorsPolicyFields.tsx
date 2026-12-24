import { Switch, TextInput, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import type { CORSConfigDto } from '@shared/control/resources/settings'
import { useT } from '../../app/i18n'
import { monoInputStyle } from '../../components/mono-input-style'
import { useSettingTools, type SettingsSectionProps } from './section-tool-utils'
import { corsFieldErrors, splitList, type CORSListKey } from './parts/browserAccessValidation'
import { styles } from './parts/browserAccessStyles'

const maxAgeBounds = { min: '0', step: '1' } as const

export function CorsPolicyFields({
  cors,
  ...props
}: SettingsSectionProps & { cors: CORSConfigDto }) {
  const { disabled } = props
  const t = useT()
  const tools = useSettingTools(props)
  const { originsError, methodsError, headersError, exposedHeadersError, maxAgeError } =
    corsFieldErrors(cors, t)

  const corsTextField = (
    id: string,
    listKey: CORSListKey,
    label: string,
    error: string | undefined,
    placeholder?: string,
    wide = false,
  ) => (
    <div key={id} {...stylex.props(styles.field, wide && styles.wide)}>
      <span {...stylex.props(styles.fieldLabel)}>{label}</span>
      <TextInput
        id={id}
        controlStyle={monoInputStyle}
        value={cors[listKey].join(', ')}
        label={label}
        isLabelHidden
        placeholder={placeholder}
        size="sm"
        isDisabled={disabled}
        status={error === undefined ? undefined : { type: 'error', message: error }}
        statusVariant="tooltip"
        onChange={(value) =>
          tools.update('cors', (next) => {
            next.values.cors[listKey] = splitList(value)
          })
        }
      />
    </div>
  )

  return (
    <div {...stylex.props(styles.corsForm)}>
      <div {...stylex.props(styles.switchField, styles.wide)}>
        <div {...stylex.props(styles.switchText)}>
          <strong {...stylex.props(styles.switchTitle)}>
            {t('settings.browserAccess.cors.enabled')}
          </strong>
          <small {...stylex.props(styles.switchHint)}>
            {t('settings.browserAccess.cors.enabledHelp')}
          </small>
        </div>
        <Switch
          value={cors.enabled}
          isDisabled={disabled}
          label={t('settings.browserAccess.cors.enabled')}
          isLabelHidden
          size="sm"
          onChange={(value) =>
            tools.update('cors', (next) => {
              next.values.cors.enabled = value
            })
          }
        />
      </div>

      {corsTextField(
        'settings-value-cors-origins',
        'allowed_origins',
        t('settings.browserAccess.cors.allowedOrigins'),
        originsError,
        t('settings.browserAccess.cors.allowedOriginsPlaceholder'),
        true,
      )}
      {corsTextField(
        'settings-value-cors-methods',
        'allowed_methods',
        t('settings.browserAccess.cors.allowedMethods'),
        methodsError,
      )}
      {corsTextField(
        'settings-value-cors-headers',
        'allowed_headers',
        t('settings.browserAccess.cors.allowedHeaders'),
        headersError,
      )}
      {corsTextField(
        'settings-value-cors-exposed',
        'exposed_headers',
        t('settings.browserAccess.cors.exposedHeaders'),
        exposedHeadersError,
      )}

      <div {...stylex.props(styles.field)}>
        <span {...stylex.props(styles.fieldLabel)}>{t('settings.browserAccess.cors.maxAge')}</span>
        <TextInput
          id="settings-value-cors-max-age"
          type="text"
          {...maxAgeBounds}
          controlStyle={monoInputStyle}
          inputMode="numeric"
          hasAutoCorrect={false}
          hasSpellCheck={false}
          value={Number.isNaN(cors.max_age) ? '' : String(cors.max_age)}
          label={t('settings.browserAccess.cors.maxAge')}
          isLabelHidden
          size="sm"
          isDisabled={disabled}
          status={maxAgeError === undefined ? undefined : { type: 'error', message: maxAgeError }}
          statusVariant="tooltip"
          onChange={(value) =>
            tools.update('cors', (next) => {
              next.values.cors.max_age = value.trim() === '' ? Number.NaN : Number(value)
            })
          }
        />
      </div>

      <div {...stylex.props(styles.switchField)}>
        <div {...stylex.props(styles.switchText)}>
          <strong {...stylex.props(styles.switchTitle)}>
            {t('settings.browserAccess.cors.allowCredentials')}
          </strong>
          <small {...stylex.props(styles.switchHint)}>
            {t('settings.browserAccess.cors.allowCredentialsHelp')}
          </small>
        </div>
        <Switch
          value={cors.allow_credentials}
          isDisabled={disabled}
          label={t('settings.browserAccess.cors.allowCredentials')}
          isLabelHidden
          size="sm"
          onChange={(value) =>
            tools.update('cors', (next) => {
              next.values.cors.allow_credentials = value
            })
          }
        />
      </div>

      <Text as="p" display="block" xstyle={styles.notice} role="note">
        {t('settings.browserAccess.cors.securityNotice')}
      </Text>
    </div>
  )
}
