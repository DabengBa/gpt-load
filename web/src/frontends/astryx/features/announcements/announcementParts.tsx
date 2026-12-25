import { Badge, Banner, Button, Card, Divider, EmptyState, Link, Stack, Text } from '@astryxdesign/core'
import { Fragment } from 'react'
import type {
  AnnouncementItemListViewProps,
  AnnouncementSourceListViewProps,
} from './announcementPartsModel'

export function SourceStatusList({
  sources,
  site,
  retryPending,
  onRetry,
  t,
}: AnnouncementSourceListViewProps) {
  const filtered = sources.filter((source) => !site || source.site_root_url === site)
  if (filtered.length === 0) return null
  return (
    <Stack direction="vertical" gap={2}>
      {filtered.map((source) => {
        const hasWarning = source.announcement.status !== 'ok' || source.notice.status !== 'ok'
        const hasError = source.announcement.status === 'error' || source.notice.status === 'error'
        const content = (
          <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
            <strong>
              {source.site_name || source.site_root_url} · {source.group.name}
            </strong>
            <Text as="span" type="supporting">
              {t('announcements.sourceAnnouncement')}:{' '}
              {t(`announcements.sourceStatus.${source.announcement.status}`)}
            </Text>
            <Text as="span" type="supporting">
              {t('announcements.sourceNotice')}:{' '}
              {t(`announcements.sourceStatus.${source.notice.status}`)}
            </Text>
            {source.announcement.status === 'error' && (
              <Text as="span" type="supporting" color="secondary">
                {t('announcements.sourceAnnouncement')}:{' '}
                {source.announcement.last_error || t('announcements.sourceFailureHelp')}
              </Text>
            )}
            {source.notice.status === 'error' && (
              <Text as="span" type="supporting" color="secondary">
                {t('announcements.sourceNotice')}:{' '}
                {source.notice.last_error || t('announcements.sourceFailureHelp')}
              </Text>
            )}
          </Stack>
        )
        const retryButton = hasError ? (
          <Button
            size="sm"
            variant="secondary"
            label={t('announcements.retry')}
            isLoading={retryPending}
            onClick={() => onRetry(source.group.id)}
          />
        ) : undefined

        if (hasWarning) {
          return (
            <Banner
              key={source.group.id}
              status="warning"
              title={content}
              endContent={retryButton}
            />
          )
        }
        return (
          <Card key={source.group.id} padding={3}>
            {content}
          </Card>
        )
      })}
    </Stack>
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
    <Stack direction="vertical" gap={3}>
      {items.map((item, index) => (
        <Fragment key={item.id}>
          {index > 0 && <Divider />}
          <Stack as="article" direction="vertical" gap={2}>
            <Stack
              direction="horizontal"
              align="center"
              justify="between"
              gap={2}
              wrap="wrap"
            >
              <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
                <Link
                  as="a"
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
              </Stack>
              <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
                <time dateTime={new Date(item.event_at_ms).toISOString()}>
                  {intl.formatDate(item.event_at_ms, {
                    dateStyle: 'medium',
                    timeStyle: 'short',
                  })}
                </time>
              </Text>
            </Stack>
            <Text as="p" type="body" display="block">
              {item.content}
            </Text>
            {item.extra && (
              <Text as="p" type="supporting" color="secondary" display="block">
                {item.extra}
              </Text>
            )}
          </Stack>
        </Fragment>
      ))}
    </Stack>
  )
}
