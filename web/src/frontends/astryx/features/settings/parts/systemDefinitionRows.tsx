import { Badge, Button } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { RefreshCw } from 'lucide-react'
import { useT } from '../../../app/i18n'
import { CopyButton } from '../../../components/CopyButton'
import { styles } from './systemInfoStyles'
import type { ReleaseUpdateDto } from '@shared/control/resources/system-update'
import type { DatabaseDriver, SecretSource, SystemInfoDto } from '@shared/control/resources/system-info'

type UpdateCheckState =
  | { kind: 'checking' }
  | { kind: 'latest' }
  | { kind: 'available'; update: ReleaseUpdateDto }
  | { kind: 'failed' }

export function SystemDefinitionRows({ info, isDevelopmentBuild, updateCheck, updateCheckPending, updateCheckTone, checkForUpdate, sourceLabel, databaseLabel }: { info: SystemInfoDto; isDevelopmentBuild: boolean; updateCheck: UpdateCheckState | null; updateCheckPending: boolean; updateCheckTone: string; checkForUpdate: () => void; sourceLabel: (source: SecretSource) => string; databaseLabel: (database: DatabaseDriver) => string }) {
  const t = useT()
  return (
(
                [
                  {
                    term: t('settings.system.version'),
                    detail: (
                      <span {...stylex.props(styles.version)}>
                        <span {...stylex.props(styles.mono)}>{info.version}</span>
                        {!isDevelopmentBuild && (
                          <span {...stylex.props(styles.updateControls)}>
                            <Button
                              variant="secondary"
                              size="sm"
                              isLoading={updateCheckPending}
                              label={t('settings.system.checkUpdate')}
                              icon={
                                <RefreshCw
                                  size={14}
                                  aria-hidden
                                  {...(updateCheckPending ? stylex.props(styles.refreshIcon) : {})}
                                />
                              }
                              onClick={() => void checkForUpdate()}
                            />
                            {updateCheck && (
                              <span
                                {...stylex.props(
                                  styles.updateResult,
                                  updateCheckTone === 'success' && styles.updateSuccess,
                                  updateCheckTone === 'warning' && styles.updateWarning,
                                  updateCheckTone === 'danger' && styles.updateDanger,
                                  updateCheckTone === 'info' && styles.updateInfo,
                                )}
                                role={updateCheck.kind === 'failed' ? 'alert' : 'status'}
                                aria-live={updateCheck.kind === 'failed' ? 'assertive' : 'polite'}
                                aria-atomic="true"
                              >
                                {updateCheck.kind === 'checking' &&
                                  t('settings.system.checkingUpdate')}
                                {updateCheck.kind === 'latest' &&
                                  t('settings.system.latestVersion')}
                                {updateCheck.kind === 'available' && (
                                  <>
                                    {t('settings.system.updateAvailable', {
                                      version: updateCheck.update.version,
                                    })}
                                    <a
                                      {...stylex.props(styles.updateLink)}
                                      href={updateCheck.update.release_url}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                    >
                                      {t('settings.system.viewRelease')}
                                    </a>
                                  </>
                                )}
                                {updateCheck.kind === 'failed' &&
                                  t('settings.system.checkUpdateFailed')}
                              </span>
                            )}
                          </span>
                        )}
                      </span>
                    ),
                  },
                  {
                    term: t('settings.system.deployment'),
                    detail: (
                      <span {...stylex.props(styles.inline)}>
                        <Badge label={t('settings.system.single')} />
                        <Badge label={databaseLabel(info.deployment.database)} />
                        <Badge label={t('settings.system.singleBinary')} />
                      </span>
                    ),
                  },
                  { term: t('settings.system.dataDir'), detail: info.data_dir, mono: true },
                  {
                    term: t('settings.system.authKey'),
                    detail: (
                      <span {...stylex.props(styles.inline)}>
                        <Badge label={sourceLabel(info.auth_key.source)} />
                        {info.auth_key.path && (
                          <span {...stylex.props(styles.path, styles.mono)}>
                            <span {...stylex.props(styles.pathText)}>{info.auth_key.path}</span>
                            <CopyButton
                              value={info.auth_key.path}
                              label={t('settings.system.copyPath')}
                              successLabel={t('common.copied')}
                              failureLabel={t('common.copyFailed')}
                            />
                          </span>
                        )}
                      </span>
                    ),
                  },
                  {
                    term: t('settings.system.encryption'),
                    detail: (
                      <span {...stylex.props(styles.inline)}>
                        <Badge variant="success" label={t('settings.system.enabled')} />
                        <Badge label={sourceLabel(info.encryption.source)} />
                        {info.encryption.path && (
                          <span {...stylex.props(styles.path, styles.mono)}>
                            <span {...stylex.props(styles.pathText)}>{info.encryption.path}</span>
                            <CopyButton
                              value={info.encryption.path}
                              label={t('settings.system.copyPath')}
                              successLabel={t('common.copied')}
                              failureLabel={t('common.copyFailed')}
                            />
                          </span>
                        )}
                      </span>
                    ),
                  },
                ] as const
              ).map((row, index, list) => (
                <div key={row.term} {...stylex.props(styles.row)}>
                  <dt {...stylex.props(styles.term, index === list.length - 1 && styles.termLast)}>
                    {row.term}
                  </dt>
                  <dd
                    {...stylex.props(styles.detail, index === list.length - 1 && styles.detailLast)}
                  >
                    {'mono' in row && row.mono ? (
                      <span {...stylex.props(styles.mono)}>{row.detail as string}</span>
                    ) : (
                      row.detail
                    )}
                  </dd>
                </div>
              ))
  )
}
