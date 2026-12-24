import { Banner, Button, Skeleton, Stack, Text, VisuallyHidden } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { useStableLoading } from '../../app/collection-loading'
import {
  systemInfoQueryOptions,
  type DatabaseDriver,
  type SecretSource,
} from '@shared/control/resources/system-info'
import { useSystemUpdateCheck } from './use-system-update-check'
import { SettingsSectionFrame } from './section-tools'
import { SystemDefinitionRows } from './parts/systemDefinitionRows'
import { SystemRuntimePanel } from './SystemRuntimePanel'

export function SystemInfoSection() {
  const t = useT()
  const { apiClient } = useAppServices()
  const infoQuery = useQuery(systemInfoQueryOptions(apiClient))
  const initialLoading = useStableLoading(infoQuery.isPending && infoQuery.data === undefined)
  const infoRefreshing = infoQuery.data !== undefined && infoQuery.isFetching
  const isDevelopmentBuild = /^v?\d+\.\d+\.\d+-dev(?:\.|$)/.test(infoQuery.data?.version ?? '')
  const { updateCheck, updateCheckPending, updateCheckTone, checkForUpdate } =
    useSystemUpdateCheck()

  const sourceLabel = (source: SecretSource): string => t(`settings.system.sources.${source}`)
  const databaseLabel = (database: DatabaseDriver): string =>
    t(`settings.system.databases.${database}`)

  const info = infoQuery.data

  return (
    <SettingsSectionFrame
      id="settings-system"
      title={t('settings.system.title')}
      description={t('settings.system.description')}
    >
      <VisuallyHidden aria-live="polite">
        {infoRefreshing ? t('settings.system.loading') : ''}
      </VisuallyHidden>

      {(infoQuery.isPending && info === undefined) || initialLoading ? (
        <Stack minHeight={320} role="status" aria-label={t('settings.system.loading')}>
          <Skeleton height={320} radius={2} />
        </Stack>
      ) : infoQuery.isError && info === undefined ? (
        <Banner
          status="error"
          role="alert"
          title={t('settings.system.loadFailed')}
          endContent={
            <Button
              variant="secondary"
              size="sm"
              label={t('common.retry')}
              onClick={() => void infoQuery.refetch()}
            />
          }
        />
      ) : info !== undefined ? (
        <Stack gap={2}>
          {infoQuery.isError && (
            <Banner
              status="warning"
              role="status"
              title={t('settings.system.stale')}
              endContent={
                <Button
                  variant="secondary"
                  size="sm"
                  label={t('common.retry')}
                  onClick={() => void infoQuery.refetch()}
                />
              }
            />
          )}
          <Stack gap={0}>
            <SystemDefinitionRows
              info={info}
              isDevelopmentBuild={isDevelopmentBuild}
              updateCheck={updateCheck}
              updateCheckPending={updateCheckPending}
              updateCheckTone={updateCheckTone}
              checkForUpdate={() => void checkForUpdate()}
              sourceLabel={sourceLabel}
              databaseLabel={databaseLabel}
            />
          </Stack>
          <Text as="p" type="supporting" color="secondary">
            {t('settings.system.securityNote')}
          </Text>
        </Stack>
      ) : null}
      <SystemRuntimePanel />
    </SettingsSectionFrame>
  )
}
