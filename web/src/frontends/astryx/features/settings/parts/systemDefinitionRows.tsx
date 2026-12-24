import { Badge, Button, Icon, Link, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { RefreshCw } from 'lucide-react'
import { useT } from '../../../app/i18n'
import { CopyButton } from '../../../components/CopyButton'
import { styles } from './systemInfoStyles'
import type { ReleaseUpdateDto } from '@shared/control/resources/system-update'
import type {
  DatabaseDriver,
  SecretSource,
  SystemInfoDto,
} from '@shared/control/resources/system-info'

type UpdateCheckState =
  | { kind: 'checking' }
  | { kind: 'latest' }
  | { kind: 'available'; update: ReleaseUpdateDto }
  | { kind: 'failed' }

export function SystemDefinitionRows({
  info,
  isDevelopmentBuild,
  updateCheck,
  updateCheckPending,
  updateCheckTone,
  checkForUpdate,
  sourceLabel,
  databaseLabel,
}: {
  info: SystemInfoDto
  isDevelopmentBuild: boolean
  updateCheck: UpdateCheckState | null
  updateCheckPending: boolean
  updateCheckTone: string
  checkForUpdate: () => void
  sourceLabel: (source: SecretSource) => string
  databaseLabel: (database: DatabaseDriver) => string
}) {
  const t = useT()
  return (
    [
      {
        term: t('settings.system.version'),
        detail: (
          <VersionDetail
            {...{
              info,
              isDevelopmentBuild,
              updateCheck,
              updateCheckPending,
              updateCheckTone,
              checkForUpdate,
            }}
          />
        ),
      },
      {
        term: t('settings.system.deployment'),
        detail: (
          <Text as="span" type="inherit" xstyle={styles.inline}>
            <Badge label={t('settings.system.single')} />
            <Badge label={databaseLabel(info.deployment.database)} />
            <Badge label={t('settings.system.singleBinary')} />
          </Text>
        ),
      },
      { term: t('settings.system.dataDir'), detail: info.data_dir, mono: true },
      {
        term: t('settings.system.authKey'),
        detail: (
          <Text as="span" type="inherit" xstyle={styles.inline}>
            <Badge label={sourceLabel(info.auth_key.source)} />
            {info.auth_key.path && (
              <Text as="span" type="inherit" xstyle={[styles.path, styles.mono]}>
                <Text as="span" type="inherit" xstyle={styles.pathText}>{info.auth_key.path}</Text>
                <CopyButton
                  value={info.auth_key.path}
                  label={t('settings.system.copyPath')}
                  successLabel={t('common.copied')}
                  failureLabel={t('common.copyFailed')}
                />
              </Text>
            )}
          </Text>
        ),
      },
      {
        term: t('settings.system.encryption'),
        detail: (
          <Text as="span" type="inherit" xstyle={styles.inline}>
            <Badge variant="success" label={t('settings.system.enabled')} />
            <Badge label={sourceLabel(info.encryption.source)} />
            {info.encryption.path && (
              <Text as="span" type="inherit" xstyle={[styles.path, styles.mono]}>
                <Text as="span" type="inherit" xstyle={styles.pathText}>{info.encryption.path}</Text>
                <CopyButton
                  value={info.encryption.path}
                  label={t('settings.system.copyPath')}
                  successLabel={t('common.copied')}
                  failureLabel={t('common.copyFailed')}
                />
              </Text>
            )}
          </Text>
        ),
      },
    ] as const
  ).map((row, index, list) => (
    <Text as="div" type="inherit" display="block" key={row.term} xstyle={styles.row}>
      <dt {...stylex.props(styles.term, index === list.length - 1 && styles.termLast)}>
        {row.term}
      </dt>
      <dd {...stylex.props(styles.detail, index === list.length - 1 && styles.detailLast)}>
        {'mono' in row && row.mono ? (
          <Text as="span" type="inherit" xstyle={styles.mono}>{row.detail as string}</Text>
        ) : (
          row.detail
        )}
      </dd>
    </Text>
  ))
}

function VersionDetail({
  info,
  isDevelopmentBuild,
  updateCheck,
  updateCheckPending,
  updateCheckTone,
  checkForUpdate,
}: {
  info: SystemInfoDto
  isDevelopmentBuild: boolean
  updateCheck: UpdateCheckState | null
  updateCheckPending: boolean
  updateCheckTone: string
  checkForUpdate: () => void
}) {
  const t = useT()
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.version}>
      <Text as="span" type="inherit" xstyle={styles.mono}>{info.version}</Text>
      {!isDevelopmentBuild && (
        <Text as="div" type="inherit" display="block" xstyle={styles.updateControls}>
          <Button
            variant="secondary"
            size="sm"
            isLoading={updateCheckPending}
            label={t('settings.system.checkUpdate')}
            icon={<Icon icon={RefreshCw} size="sm" />}
            onClick={() => checkForUpdate()}
          />
          {updateCheck && (
            <Text
              as="span"
              type="inherit"
              xstyle={[
                styles.updateResult,
                updateCheckTone === 'success' && styles.updateSuccess,
                updateCheckTone === 'warning' && styles.updateWarning,
                updateCheckTone === 'danger' && styles.updateDanger,
                updateCheckTone === 'info' && styles.updateInfo,
              ]}
              role={updateCheck.kind === 'failed' ? 'alert' : 'status'}
              aria-live={updateCheck.kind === 'failed' ? 'assertive' : 'polite'}
              aria-atomic="true"
            >
              {updateCheck.kind === 'checking' && t('settings.system.checkingUpdate')}
              {updateCheck.kind === 'latest' && t('settings.system.latestVersion')}
              {updateCheck.kind === 'available' && (
                <>
                  {t('settings.system.updateAvailable', {
                    version: updateCheck.update.version,
                  })}
                  <Link
                    xstyle={styles.updateLink}
                    href={updateCheck.update.release_url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {t('settings.system.viewRelease')}
                  </Link>
                </>
              )}
              {updateCheck.kind === 'failed' && t('settings.system.checkUpdateFailed')}
            </Text>
          )}
        </Text>
      )}
    </Text>
  )
}
