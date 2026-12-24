import {
  Badge,
  Button,
  Code,
  Divider,
  Icon,
  Link,
  Stack,
  StackItem,
  Text,
} from '@astryxdesign/core'
import { RefreshCw } from 'lucide-react'
import { useT } from '../../../app/i18n'
import { CopyButton } from '../../../components/CopyButton'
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
          <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
            <Badge label={t('settings.system.single')} />
            <Badge label={databaseLabel(info.deployment.database)} />
            <Badge label={t('settings.system.singleBinary')} />
          </Stack>
        ),
      },
      { term: t('settings.system.dataDir'), detail: info.data_dir, mono: true },
      {
        term: t('settings.system.authKey'),
        detail: (
          <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
            <Badge label={sourceLabel(info.auth_key.source)} />
            {info.auth_key.path && (
              <Stack direction="horizontal" align="center" gap={2}>
                <Code color="secondary">{info.auth_key.path}</Code>
                <CopyButton
                  value={info.auth_key.path}
                  label={t('settings.system.copyPath')}
                  successLabel={t('common.copied')}
                  failureLabel={t('common.copyFailed')}
                />
              </Stack>
            )}
          </Stack>
        ),
      },
      {
        term: t('settings.system.encryption'),
        detail: (
          <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
            <Badge variant="success" label={t('settings.system.enabled')} />
            <Badge label={sourceLabel(info.encryption.source)} />
            {info.encryption.path && (
              <Stack direction="horizontal" align="center" gap={2}>
                <Code color="secondary">{info.encryption.path}</Code>
                <CopyButton
                  value={info.encryption.path}
                  label={t('settings.system.copyPath')}
                  successLabel={t('common.copied')}
                  failureLabel={t('common.copyFailed')}
                />
              </Stack>
            )}
          </Stack>
        ),
      },
    ] as const
  ).map((row, index, list) => (
    <Stack key={row.term} gap={0}>
      <Stack direction="horizontal" align="center" wrap="wrap" gap={4} paddingBlock={2}>
        <Stack width={150}>
          <Text as="span" type="supporting" color="secondary" weight="semibold">
            {row.term}
          </Text>
        </Stack>
        <StackItem size="fill">
          <Text as="div" type="supporting" color="secondary">
            {'mono' in row && row.mono ? (
              <Code color="secondary">{row.detail as string}</Code>
            ) : (
              row.detail
            )}
          </Text>
        </StackItem>
      </Stack>
      {index < list.length - 1 && <Divider />}
    </Stack>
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
  const badgeVariant =
    updateCheckTone === 'success'
      ? 'success'
      : updateCheckTone === 'warning'
        ? 'warning'
        : updateCheckTone === 'danger'
          ? 'error'
          : 'neutral'
  return (
    <Stack direction="horizontal" align="center" wrap="wrap" gap={3}>
      <Code color="secondary">{info.version}</Code>
      {!isDevelopmentBuild && (
        <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
          <Button
            variant="secondary"
            size="sm"
            isLoading={updateCheckPending}
            label={t('settings.system.checkUpdate')}
            icon={<Icon icon={RefreshCw} size="sm" />}
            onClick={() => checkForUpdate()}
          />
          {updateCheck && (
            <Stack
              direction="horizontal"
              align="center"
              wrap="wrap"
              gap={1}
              role={updateCheck.kind === 'failed' ? 'alert' : 'status'}
              aria-live={updateCheck.kind === 'failed' ? 'assertive' : 'polite'}
              aria-atomic="true"
            >
              {updateCheck.kind === 'checking' && (
                <Badge variant={badgeVariant} label={t('settings.system.checkingUpdate')} />
              )}
              {updateCheck.kind === 'latest' && (
                <Badge variant={badgeVariant} label={t('settings.system.latestVersion')} />
              )}
              {updateCheck.kind === 'available' && (
                <>
                  <Badge
                    variant={badgeVariant}
                    label={t('settings.system.updateAvailable', {
                      version: updateCheck.update.version,
                    })}
                  />
                  <Link
                    href={updateCheck.update.release_url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {t('settings.system.viewRelease')}
                  </Link>
                </>
              )}
              {updateCheck.kind === 'failed' && (
                <Badge variant={badgeVariant} label={t('settings.system.checkUpdateFailed')} />
              )}
            </Stack>
          )}
        </Stack>
      )}
    </Stack>
  )
}
