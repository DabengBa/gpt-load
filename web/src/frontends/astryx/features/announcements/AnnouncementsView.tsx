import { Badge, Button, EmptyState, Selector, Skeleton, TextInput } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { Search, TriangleAlert } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useIntl } from 'react-intl'

import { announcementsQueryOptions } from '@shared/control/resources/announcements'
import { retryGroupSiteInfo } from '@shared/control/resources/groups'
import { controlQueryKeys } from '@shared/control/query-keys'
import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { ContentPanel } from '../../components/ContentPanel'
import { groupDetailHref } from '../groups/group-detail-href'
import { AnnouncementItemList, SourceStatusList } from './announcementParts'
import { styles } from './announcementsStyles'

export function AnnouncementsView() {
  const t = useT()
  const navigate = useNavigate()
  const intl = useIntl()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const [site, setSite] = useState(
    () => new URLSearchParams(window.location.search).get('site') ?? '',
  )
  const [q, setQ] = useState('')
  useEffect(() => {
    const syncSite = () => setSite(new URLSearchParams(window.location.search).get('site') ?? '')
    window.addEventListener('popstate', syncSite)
    return () => window.removeEventListener('popstate', syncSite)
  }, [])
  const filters = { ...(site ? { site } : {}), ...(q.trim() ? { q: q.trim() } : {}) }
  const query = useQuery({
    ...announcementsQueryOptions(apiClient, filters),
    placeholderData: keepPreviousData,
  })
  const retry = useMutation({
    mutationFn: (groupId: number) => retryGroupSiteInfo(apiClient, groupId),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['control', 'announcements'] }),
        queryClient.invalidateQueries({ queryKey: controlQueryKeys.groups.all }),
      ])
    },
  })
  const sites = query.data?.sites ?? []
  const sources = query.data?.sources ?? []
  const sourceSites = sources
    .filter((s) => !sites.some((option) => option.site_root_url === s.site_root_url))
    .filter(
      (s, index, all) =>
        all.findIndex((other) => other.site_root_url === s.site_root_url) === index,
    )
  const items = [...(query.data?.items ?? [])].sort(
    (a, b) => b.event_at_ms - a.event_at_ms || a.id.localeCompare(b.id),
  )
  return (
    <section {...stylex.props(styles.page)} aria-labelledby="announcements-title">
      <header {...stylex.props(styles.heading)}>
        <h1 id="announcements-title" data-shell-page-title {...stylex.props(styles.title)}>
          {t('nav.announcements')}
        </h1>
        {query.data && !query.isPlaceholderData && (
          <Badge variant="neutral" label={intl.formatNumber(items.length)} />
        )}
      </header>
      <ContentPanel>
        <div {...stylex.props(styles.toolbar)}>
          <Selector
            size="sm"
            variant="input"
            label={t('announcements.site')}
            isLabelHidden
            options={[
              { value: '', label: t('announcements.allSites') },
              ...(site &&
              !sites.some((s) => s.site_root_url === site) &&
              !sourceSites.some((s) => s.site_root_url === site)
                ? [{ value: site, label: site }]
                : []),
              ...sites.map((s) => ({
                value: s.site_root_url,
                label: s.site_name || s.site_root_url,
              })),
              ...sourceSites.map((s) => ({
                value: s.site_root_url,
                label: s.site_name || s.site_root_url,
              })),
            ]}
            value={site}
            onChange={(value) => {
              setSite(value)
              const url = new URL(window.location.href)
              if (value) url.searchParams.set('site', value)
              else url.searchParams.delete('site')
              window.history.replaceState(window.history.state, '', url)
            }}
          />
          <TextInput
            size="sm"
            label={t('announcements.search')}
            isLabelHidden
            placeholder={t('announcements.searchPlaceholder')}
            startIcon={<Search size={14} aria-hidden />}
            value={q}
            onChange={setQ}
          />
        </div>
        {query.isPending || query.isPlaceholderData ? (
          <div
            {...stylex.props(styles.loading)}
            role="status"
            aria-label={t('common.asyncLoading')}
          >
            <Skeleton height={80} radius={2} />
            <Skeleton height={80} radius={2} />
          </div>
        ) : query.isError && !query.data ? (
          <EmptyState
            title={t('announcements.error')}
            description={t('groups.collection.errorDescription')}
            headingLevel={2}
            actions={
              <Button
                size="sm"
                variant="secondary"
                label={t('announcements.retry')}
                onClick={() => void query.refetch()}
              />
            }
          />
        ) : (
          <>
            {query.isError && (
              <div {...stylex.props(styles.stale)} role="status">
                <TriangleAlert size={14} aria-hidden />
                {t('groups.collection.stale')}{' '}
                <Button
                  size="sm"
                  variant="secondary"
                  label={t('announcements.retry')}
                  onClick={() => void query.refetch()}
                />
              </div>
            )}
            <SourceStatusList
              sources={sources}
              site={site}
              retryPending={retry.isPending}
              onRetry={(id) => retry.mutate(id)}
              t={t}
            />
            <AnnouncementItemList
              items={items}
              q={q}
              site={site}
              setQ={setQ}
              setSite={setSite}
              onGroupClick={(id) => void navigate({ to: groupDetailHref(id) })}
              intl={intl}
              t={t}
            />
          </>
        )}
      </ContentPanel>
    </section>
  )
}
