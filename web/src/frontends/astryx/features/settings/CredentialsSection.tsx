import { Badge, Button, Code, Skeleton, Stack, Text } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'

import { systemInfoQueryOptions } from '@shared/control/resources/system-info'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { ContentPanel } from '../../components/ContentPanel'
import { InlineNotice } from '../../components/InlineNotice'
import { AgentCredentialsPanel } from './AgentCredentialsPanel'
import { AccessKeysPanel } from './AccessKeysPanel'
import { SettingsSectionFrame } from './section-tools'

// Administrator sign-in key status — deployment-managed, so this block only
// reports the configured source (and key-file path) from /api/system/info; the
// secret itself is never rendered.
function AdminKeyBlock() {
  const t = useT()
  const { apiClient } = useAppServices()
  const systemInfo = useQuery(systemInfoQueryOptions(apiClient))
  const authKey = systemInfo.data?.auth_key

  return (
    <Stack gap={3}>
      <Stack gap={1}>
        <Text as="h3" type="label" weight="semibold">
          {t('settings.credentials.adminTitle')}
        </Text>
        <Text as="p" display="block" type="supporting" color="secondary">
          {t('settings.credentials.adminDescription')}
        </Text>
      </Stack>
      {systemInfo.isPending ? (
        <Skeleton height={28} radius={2} />
      ) : systemInfo.isError || authKey === undefined ? (
        <InlineNotice
          tone="danger"
          action={
            <Button
              variant="secondary"
              size="sm"
              label={t('common.retry')}
              onClick={() => void systemInfo.refetch()}
            />
          }
        >
          {t('settings.credentials.adminLoadFailed')}
        </InlineNotice>
      ) : (
        <>
          <Stack direction="horizontal" wrap="wrap" align="center" gap={2}>
            <Text as="span" type="supporting" color="secondary">
              {t('settings.credentials.adminSource')}
            </Text>
            <Badge
              variant="neutral"
              label={t(
                authKey.source === 'environment'
                  ? 'settings.system.sources.environment'
                  : 'settings.system.sources.key_file',
              )}
            />
            {authKey.path !== null && <Code>{authKey.path}</Code>}
          </Stack>
          <Text as="p" display="block" type="supporting" color="secondary">
            {t('settings.credentials.adminNote')}
          </Text>
        </>
      )}
    </Stack>
  )
}

/**
 * "Keys and access" settings section: read-only administrator-key status, the
 * client access-key collection/drawer (moved off the standalone /access-keys
 * page), and Agent credential management. Mutations here are independent of
 * the runtime-settings draft — every action submits immediately.
 */
export function CredentialsSection() {
  const t = useT()
  return (
    <SettingsSectionFrame
      id="settings-credentials"
      title={t('settings.credentials.title')}
      description={t('settings.credentials.description')}
    >
      <Stack gap={5}>
        <ContentPanel>
          <AdminKeyBlock />
        </ContentPanel>
        <ContentPanel>
          <AccessKeysPanel />
        </ContentPanel>
        <ContentPanel>
          <AgentCredentialsPanel />
        </ContentPanel>
      </Stack>
    </SettingsSectionFrame>
  )
}
