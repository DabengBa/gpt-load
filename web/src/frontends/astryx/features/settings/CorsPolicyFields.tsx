import { Banner, Card, Grid, Stack, Switch, Text, TextInput, Toolbar } from '@astryxdesign/core'
import type { CORSConfigDto } from '@shared/control/resources/settings'
import { useT } from '../../app/i18n'
import { monoInputStyle } from '../../components/mono-input-style'
import { useSettingTools, type SettingsSectionProps } from './section-tool-utils'
import { corsFieldErrors, splitList, type CORSListKey } from './parts/browserAccessValidation'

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
  ) => (
    <TextInput
      key={id}
      id={id}
      controlStyle={monoInputStyle}
      value={cors[listKey].join(', ')}
      label={label}
      placeholder={placeholder}
      size="sm"
      width="100%"
      isDisabled={disabled}
      status={error === undefined ? undefined : { type: 'error', message: error }}
      statusVariant="tooltip"
      onChange={(value) =>
        tools.update('cors', (next) => {
          next.values.cors[listKey] = splitList(value)
        })
      }
    />
  )

  return (
    <Card variant="muted" padding={4} maxWidth={960}>
      <Stack gap={3}>
        <Toolbar
          label={t('settings.browserAccess.cors.enabled')}
          startContent={
            <Stack gap={0.5}>
              <Text as="span" type="body" weight="semibold">
                {t('settings.browserAccess.cors.enabled')}
              </Text>
              <Text as="span" type="supporting" color="secondary">
                {t('settings.browserAccess.cors.enabledHelp')}
              </Text>
            </Stack>
          }
          endContent={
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
          }
        />

        {corsTextField(
          'settings-value-cors-origins',
          'allowed_origins',
          t('settings.browserAccess.cors.allowedOrigins'),
          originsError,
          t('settings.browserAccess.cors.allowedOriginsPlaceholder'),
        )}

        <Grid columns={{ minWidth: 240, max: 2 }} gap={3}>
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
            size="sm"
            width="100%"
            isDisabled={disabled}
            status={maxAgeError === undefined ? undefined : { type: 'error', message: maxAgeError }}
            statusVariant="tooltip"
            onChange={(value) =>
              tools.update('cors', (next) => {
                next.values.cors.max_age = value.trim() === '' ? Number.NaN : Number(value)
              })
            }
          />
        </Grid>

        <Toolbar
          label={t('settings.browserAccess.cors.allowCredentials')}
          startContent={
            <Stack gap={0.5}>
              <Text as="span" type="body" weight="semibold">
                {t('settings.browserAccess.cors.allowCredentials')}
              </Text>
              <Text as="span" type="supporting" color="secondary">
                {t('settings.browserAccess.cors.allowCredentialsHelp')}
              </Text>
            </Stack>
          }
          endContent={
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
          }
        />

        <Banner
          status="warning"
          role="note"
          title={t('settings.browserAccess.cors.securityNotice')}
        />
      </Stack>
    </Card>
  )
}
