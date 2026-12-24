import { Button, Skeleton, Icon, Text } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import * as stylex from '@stylexjs/stylex'
import { TriangleAlert } from 'lucide-react'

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
import { styles } from './parts/systemInfoStyles'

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
      <Text as="span" type="inherit" aria-live="polite" xstyle={styles.liveRegion}>
        {infoRefreshing ? t('settings.system.loading') : ''}
      </Text>

      {(infoQuery.isPending && info === undefined) || initialLoading ? (
        <Text as="div" type="inherit" display="block"
          role="status"
          aria-label={t('settings.system.loading')}
          xstyle={styles.skeleton}
        >
          <Skeleton height={320} radius={2} />
        </Text>
      ) : infoQuery.isError && info === undefined ? (
        <Text as="div" type="inherit" display="block" xstyle={styles.errorBox} role="alert">
          <Icon icon={TriangleAlert} size="sm" />
          <Text as="span" type="inherit">{t('settings.system.loadFailed')}</Text>
          <Button
            variant="secondary"
            size="sm"
            label={t('common.retry')}
            onClick={() => void infoQuery.refetch()}
          />
        </Text>
      ) : info !== undefined ? (
        <>
          {infoQuery.isError && (
            <Text as="div" type="inherit" display="block" xstyle={styles.staleBanner} role="status">
              <Icon icon={TriangleAlert} size="xsm" />
              <Text as="span" type="inherit">{t('settings.system.stale')}</Text>
              <Button
                variant="secondary"
                size="sm"
                label={t('common.retry')}
                onClick={() => void infoQuery.refetch()}
              />
            </Text>
          )}
          <Text as="div" type="inherit" display="block" xstyle={styles.panel}>
            <dl {...stylex.props(styles.definition)}>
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
            </dl>
          </Text>
          <Text as="p" display="block" xstyle={styles.securityNote}>
            {t('settings.system.securityNote')}
          </Text>
        </>
      ) : null}
      <SystemRuntimePanel />
    </SettingsSectionFrame>
  )
}
