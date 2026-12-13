import type { AnnouncementItemDto, AnnouncementSourceDto } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'

export type AnnounceT = (id: MessageId, values?: Record<string, string | number>) => string
type AnnounceIntl = {
  formatDate: (value: number, options: Intl.DateTimeFormatOptions) => string
}

export interface AnnouncementSourceListViewProps {
  sources: AnnouncementSourceDto[]
  site: string
  retryPending: boolean
  onRetry: (id: number) => void
  t: AnnounceT
}

export interface AnnouncementItemListViewProps {
  items: AnnouncementItemDto[]
  q: string
  site: string
  setQ: (value: string) => void
  setSite: (value: string) => void
  onGroupClick: (id: number) => void
  intl: AnnounceIntl
  t: AnnounceT
}

export function announcementItemSort(a: AnnouncementItemDto, b: AnnouncementItemDto): number {
  return b.event_at_ms - a.event_at_ms || a.id.localeCompare(b.id)
}

export function announcementSourceSites(
  sources: AnnouncementSourceDto[],
  sites: readonly Pick<AnnouncementSourceDto, 'site_root_url'>[],
): AnnouncementSourceDto[] {
  return sources
    .filter((source) => !sites.some((site) => site.site_root_url === source.site_root_url))
    .filter(
      (source, index, all) =>
        all.findIndex((other) => other.site_root_url === source.site_root_url) === index,
    )
}

export function announcementSiteOptions(
  sites: readonly (Pick<AnnouncementSourceDto, 'site_root_url'> & { site_name?: string })[],
  sourceSites: readonly (Pick<AnnouncementSourceDto, 'site_root_url'> & { site_name?: string })[],
  site: string,
  t: AnnounceT,
): Array<{ value: string; label: string }> {
  const choices = [...sites, ...sourceSites]
  const selectedMissing = site !== '' && !choices.some((choice) => choice.site_root_url === site)
  return [
    { value: '', label: t('announcements.allSites') },
    ...(selectedMissing ? [{ value: site, label: site }] : []),
    ...choices.map((choice) => ({
      value: choice.site_root_url,
      label: choice.site_name || choice.site_root_url,
    })),
  ]
}
