import {
  Badge,
  Banner,
  Button,
  EmptyState,
  Grid,
  Heading,
  Icon,
  Selector,
  Skeleton,
  Stack,
  TextInput,
} from '@astryxdesign/core'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { Search } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useIntl } from 'react-intl'

import { announcementsQueryOptions } from '@shared/control/resources/announcements'
import { retryGroupSiteInfo } from '@shared/control/resources/groups'
import { controlQueryKeys } from '@shared/control/query-keys'
import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { ContentPanel } from '../../components/ContentPanel'
import { groupDetailHref } from '../groups/group-detail-href'
import {
  announcementItemSort,
  announcementSiteOptions,
  announcementSourceSites,
} from './announcementPartsModel'
import { AnnouncementItemList, SourceStatusList } from './announcementParts'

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
  const sourceSites = announcementSourceSites(sources, sites)
  const siteOptions = announcementSiteOptions(sites, sourceSites, site, t)
  const items = [...(query.data?.items ?? [])].sort(announcementItemSort)
  return (
    <Stack as="section" direction="vertical" gap={3} padding={4} aria-labelledby="announcements-title">
      <Stack as="header" direction="horizontal" align="center" gap={2}>
        <Heading level={1} id="announcements-title" data-shell-page-title>
          {t('nav.announcements')}
        </Heading>
        {query.data && !query.isPlaceholderData && (
          <Badge variant="neutral" label={intl.formatNumber(items.length)} />
        )}
      </Stack>
      <ContentPanel>
        <Stack direction="vertical" gap={3}>
          <Grid columns={{ minWidth: 220 }} gap={2}>
            <Selector
              size="sm"
              variant="input"
              label={t('announcements.site')}
              isLabelHidden
              options={siteOptions}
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
              startIcon={<Icon icon={Search} size="sm" />}
              value={q}
              onChange={setQ}
            />
          </Grid>
          {query.isPending || query.isPlaceholderData ? (
            <Stack
              direction="vertical"
              gap={2}
              role="status"
              aria-label={t('common.asyncLoading')}
            >
              <Skeleton height={80} radius={2} />
              <Skeleton height={80} radius={2} />
            </Stack>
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
            <Stack direction="vertical" gap={3}>
              {query.isError && (
                <Banner
                  status="warning"
                  role="status"
                  title={t('groups.collection.stale')}
                  endContent={
                    <Button
                      size="sm"
                      variant="secondary"
                      label={t('announcements.retry')}
                      onClick={() => void query.refetch()}
                    />
                  }
                />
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
            </Stack>
          )}
        </Stack>
      </ContentPanel>
    </Stack>
  )
}
