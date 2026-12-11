import { Button, Skeleton } from '@astryxdesign/core'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import * as stylex from '@stylexjs/stylex'
import { TriangleAlert } from 'lucide-react'
import { useState } from 'react'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { useStableLoading } from '../../app/collection-loading'
import { controlQueryKeys } from '@shared/control/query-keys'
import {
  systemInfoQueryOptions,
  type DatabaseDriver,
  type SecretSource,
} from '@shared/control/resources/system-info'
import {
  getSystemUpdate,
  systemUpdateQueryOptions,
  type ReleaseUpdateDto,
} from '@shared/control/resources/system-update'
import { RequestCancelledError } from '@shared/http/errors'
import { SettingsSectionFrame } from './section-tools'
import { SystemDefinitionRows } from './parts/systemDefinitionRows'
import { styles } from './parts/systemInfoStyles'

type UpdateCheckState =
  | { kind: 'checking' }
  | { kind: 'latest' }
  | { kind: 'available'; update: ReleaseUpdateDto }
  | { kind: 'failed' }

export function SystemInfoSection() {
  const t = useT()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const infoQuery = useQuery(systemInfoQueryOptions(apiClient))
  const initialLoading = useStableLoading(infoQuery.isPending && infoQuery.data === undefined)
  const infoRefreshing = infoQuery.data !== undefined && infoQuery.isFetching
  const updateQuery = useQuery(systemUpdateQueryOptions(apiClient))
  const isDevelopmentBuild = /^v?\d+\.\d+\.\d+-dev(?:\.|$)/.test(infoQuery.data?.version ?? '')

  const [manualUpdateCheck, setManualUpdateCheck] = useState<UpdateCheckState | null>(null)
  const [updateCheckPending, setUpdateCheckPending] = useState(false)
  const updateCheck: UpdateCheckState | null =
    manualUpdateCheck ??
    (updateQuery.data?.update ? { kind: 'available', update: updateQuery.data.update } : null)
  const updateCheckTone =
    updateCheck?.kind === 'latest'
      ? 'success'
      : updateCheck?.kind === 'available'
        ? 'warning'
        : updateCheck?.kind === 'failed'
          ? 'danger'
          : 'info'

  const checkForUpdate = async (): Promise<void> => {
    if (updateCheckPending) return
    const previousCheck = updateCheck
    setUpdateCheckPending(true)
    setManualUpdateCheck({ kind: 'checking' })
    try {
      const result = await getSystemUpdate(apiClient, undefined, true)
      queryClient.setQueryData(controlQueryKeys.systemUpdate(), result)
      setManualUpdateCheck(
        result.update ? { kind: 'available', update: result.update } : { kind: 'latest' },
      )
    } catch (error) {
      if (error instanceof RequestCancelledError) {
        setManualUpdateCheck(previousCheck)
        return
      }
      setManualUpdateCheck(previousCheck ?? { kind: 'failed' })
    } finally {
      setUpdateCheckPending(false)
    }
  }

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
      <span aria-live="polite" {...stylex.props(styles.liveRegion)}>
        {infoRefreshing ? t('settings.system.loading') : ''}
      </span>

      {(infoQuery.isPending && info === undefined) || initialLoading ? (
        <div
          role="status"
          aria-label={t('settings.system.loading')}
          {...stylex.props(styles.skeleton)}
        >
          <Skeleton height={320} radius={2} />
        </div>
      ) : infoQuery.isError && info === undefined ? (
        <div {...stylex.props(styles.errorBox)} role="alert">
          <TriangleAlert size={16} aria-hidden />
          <span>{t('settings.system.loadFailed')}</span>
          <Button
            variant="secondary"
            size="sm"
            label={t('common.retry')}
            onClick={() => void infoQuery.refetch()}
          />
        </div>
      ) : info !== undefined ? (
        <>
          {infoQuery.isError && (
            <div {...stylex.props(styles.staleBanner)} role="status">
              <TriangleAlert size={13} aria-hidden />
              <span>{t('settings.system.stale')}</span>
              <Button
                variant="secondary"
                size="sm"
                label={t('common.retry')}
                onClick={() => void infoQuery.refetch()}
              />
            </div>
          )}
          <div {...stylex.props(styles.panel)}>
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
          </div>
          <p {...stylex.props(styles.securityNote)}>{t('settings.system.securityNote')}</p>
        </>
      ) : null}
    </SettingsSectionFrame>
  )
}
