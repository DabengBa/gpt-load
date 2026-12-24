import { Badge, Button, EmptyState, Link, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import type {
  AnnouncementItemListViewProps,
  AnnouncementSourceListViewProps,
} from './announcementPartsModel'
import { styles } from './announcementsStyles'

export function SourceStatusList({
  sources,
  site,
  retryPending,
  onRetry,
  t,
}: AnnouncementSourceListViewProps) {
  return (
    <>
      {sources
        .filter((source) => !site || source.site_root_url === site)
        .map((source) => (
          <Text as="div" type="inherit" display="block"
            key={source.group.id}
            xstyle={[styles.source,
              (source.announcement.status !== 'ok' || source.notice.status !== 'ok') &&
                styles.sourceWarning]}
          >
            <strong>
              {source.site_name || source.site_root_url} · {source.group.name}
            </strong>
            <Text as="span" type="inherit">
              {t('announcements.sourceAnnouncement')}:{' '}
              {t(`announcements.sourceStatus.${source.announcement.status}`)}
            </Text>
            <Text as="span" type="inherit">
              {t('announcements.sourceNotice')}:{' '}
              {t(`announcements.sourceStatus.${source.notice.status}`)}
            </Text>
            {(source.announcement.status === 'error' || source.notice.status === 'error') && (
              <>
                {source.announcement.status === 'error' && (
                  <Text as="span" type="inherit" xstyle={styles.sourceHelp}>
                    {t('announcements.sourceAnnouncement')}:{' '}
                    {source.announcement.last_error || t('announcements.sourceFailureHelp')}
                  </Text>
                )}
                {source.notice.status === 'error' && (
                  <Text as="span" type="inherit" xstyle={styles.sourceHelp}>
                    {t('announcements.sourceNotice')}:{' '}
                    {source.notice.last_error || t('announcements.sourceFailureHelp')}
                  </Text>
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
          </Text>
        ))}
    </>
  )
}

export function AnnouncementItemList({
  items,
  q,
  site,
  setQ,
  setSite,
  onGroupClick,
  intl,
  t,
}: AnnouncementItemListViewProps) {
  return items.length === 0 ? (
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
    <Text as="div" type="inherit" display="block" xstyle={styles.list}>
      {items.map((item) => (
        <article key={item.id} {...stylex.props(styles.item)}>
          <Text as="div" type="inherit" display="block" xstyle={styles.meta}>
            <Link
              xstyle={styles.siteLink}
              href={item.site_root_url}
              target="_blank"
              rel="noopener noreferrer"
            >
              {item.site_name || item.site_root_url}
            </Link>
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
          </Text>
          <Text as="p" display="block" xstyle={styles.content}>
            {item.content}
          </Text>
          {item.extra && (
            <Text as="p" display="block" xstyle={[styles.content, styles.extra]}>
              {item.extra}
            </Text>
          )}
        </article>
      ))}
    </Text>
  )
}
