import { Badge, Button, EmptyState } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { useIntl } from 'react-intl'
import { useT } from '../../app/i18n'
import { styles } from './announcementsStyles'
import type { AnnouncementItemDto, AnnouncementSourceDto } from '@shared/control/types'

type UseT = ReturnType<typeof useT>
type UseIntl = ReturnType<typeof useIntl>

export interface SourceStatusListProps {
  sources: AnnouncementSourceDto[]
  site: string
  retryPending: boolean
  onRetry: (id: number) => void
  t: UseT
}

export function SourceStatusList({ sources, site, retryPending, onRetry, t }: SourceStatusListProps) {
  return (
sources
              .filter((source) => !site || source.site_root_url === site)
              .map((source) => (
                <div
                  key={source.group.id}
                  {...stylex.props(
                    styles.source,
                    (source.announcement.status !== 'ok' || source.notice.status !== 'ok') &&
                      styles.sourceWarning,
                  )}
                >
                  <strong>
                    {source.site_name || source.site_root_url} · {source.group.name}
                  </strong>
                  <span>
                    {t('announcements.sourceAnnouncement')}:{' '}
                    {t(`announcements.sourceStatus.${source.announcement.status}`)}
                  </span>
                  <span>
                    {t('announcements.sourceNotice')}:{' '}
                    {t(`announcements.sourceStatus.${source.notice.status}`)}
                  </span>
                  {(source.announcement.status === 'error' || source.notice.status === 'error') && (
                    <>
                      {source.announcement.status === 'error' && (
                        <span {...stylex.props(styles.sourceHelp)}>
                          {t('announcements.sourceAnnouncement')}:{' '}
                          {source.announcement.last_error || t('announcements.sourceFailureHelp')}
                        </span>
                      )}
                      {source.notice.status === 'error' && (
                        <span {...stylex.props(styles.sourceHelp)}>
                          {t('announcements.sourceNotice')}:{' '}
                          {source.notice.last_error || t('announcements.sourceFailureHelp')}
                        </span>
                      )}
                      <Button
                        size="sm"
                        variant="secondary"
                        label={t('announcements.retry')}
                        isLoading={retryPending}
                        onClick={() => onRetry(source.group.id)}
                      />
                    </>
                  )}
                </div>
              ))
  )
}

export interface AnnouncementItemListProps {
  items: AnnouncementItemDto[]
  q: string
  setQ: (value: string) => void
  site: string
  setSite: (value: string) => void
  onGroupClick: (id: number) => void
  intl: UseIntl
  t: UseT
}

export function AnnouncementItemList({ items, q, site, setQ, setSite, onGroupClick, intl, t }: AnnouncementItemListProps) {
  return (
items.length === 0 ? (
              <EmptyState
                headingLevel={2}
                title={q.trim() || site ? t('announcements.noMatches') : t('announcements.empty')}
                actions={
                  (q.trim() || site) && (
                    <Button
                      size="sm"
                      variant="secondary"
                      label={t('announcements.clearFilters')}
                      onClick={() => {
                        setQ('')
                        setSite('')
                        const url = new URL(window.location.href)
                        url.searchParams.delete('site')
                        window.history.replaceState(window.history.state, '', url)
                      }}
                    />
                  )
                }
              />
            ) : (
              <div {...stylex.props(styles.list)}>
                {items.map((item) => (
                  <article key={item.id} {...stylex.props(styles.item)}>
                    <div {...stylex.props(styles.meta)}>
                      <a
                        {...stylex.props(styles.siteLink)}
                        href={item.site_root_url}
                        target="_blank"
                        rel="noopener noreferrer"
                      >
                        {item.site_name || item.site_root_url}
                      </a>
                      {item.groups.map((group) => (
                        <Button
                          key={group.id}
                          size="sm"
                          variant="ghost"
                          label={group.name}
                          onClick={() => onGroupClick(group.id)}
                        />
                      ))}
                      {item.level && (
                        <Badge
                          variant={
                            item.level === 'error'
                              ? 'error'
                              : item.level === 'success'
                                ? 'success'
                                : 'neutral'
                          }
                          label={item.level}
                        />
                      )}
                      <time
                        {...stylex.props(styles.time)}
                        dateTime={new Date(item.event_at_ms).toISOString()}
                      >
                        {intl.formatDate(item.event_at_ms, {
                          dateStyle: 'medium',
                          timeStyle: 'short',
                        })}
                      </time>
                    </div>
                    <p {...stylex.props(styles.content)}>{item.content}</p>
                    {item.extra && (
                      <p {...stylex.props(styles.content, styles.extra)}>{item.extra}</p>
                    )}
                  </article>
                ))}
              </div>
            )
  )
}
