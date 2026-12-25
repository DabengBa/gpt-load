import {
  Badge,
  HStack,
  Icon,
  IconButton,
  Link,
  StatusDot,
  Switch,
  Table,
  Text,
  Tooltip,
  VStack,
  pixel,
  proportional,
  useTablePagination,
  useTableStickyColumns,
  type TableColumn,
} from '@astryxdesign/core'
import { useNavigate } from '@tanstack/react-router'
import { ArrowRight, Copy, ExternalLink, KeyRound, MoveHorizontal } from 'lucide-react'
import { useMemo, type ReactNode } from 'react'
import { useIntl } from 'react-intl'

import type { MessageId } from '@shared/i18n/message-ids'

import type {
  CredentialStatus,
  GroupCollectionItemDto,
  GroupCollectionStatus,
  GroupCollectionPaginationDto,
} from '@shared/control/types'
import type { ChannelDto } from '@shared/control/resources/channels'

import { formatGroupRatio } from '@shared/domain/groups/settings/group-settings-patch'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { useMediaQuery } from '../../app/use-media-query'
import { ChannelIcon } from '../../components/ChannelIcon'
import { GroupDeleteDialog } from './settings/GroupDeleteDialog'
import { groupDetailHref } from './group-detail-href'

type GroupRow = GroupCollectionItemDto & Record<string, unknown>

const statusLabelIds: Record<GroupCollectionStatus, MessageId> = {
  available: 'groups.collection.status.available',
  unavailable: 'groups.collection.status.unavailable',
  disabled: 'groups.collection.status.disabled',
}

function groupEnabled(
  group: GroupCollectionItemDto,
  optimistic: ReadonlyMap<number, boolean>,
): boolean {
  return optimistic.get(group.id) ?? group.status !== 'disabled'
}

function statusBadgeVariant(status: GroupCollectionStatus): 'success' | 'error' | 'neutral' {
  return status === 'available' ? 'success' : status === 'unavailable' ? 'error' : 'neutral'
}

function credentialDotVariant(
  status: CredentialStatus | null,
  configured: boolean,
): 'success' | 'error' | 'warning' | 'neutral' {
  if (configured && status === 'available') return 'success'
  if (status === 'blacklisted') return 'error'
  if (status === 'cooldown') return 'warning'
  return 'neutral'
}

export interface GroupCollectionTableProps {
  items: GroupCollectionItemDto[]
  pagination: GroupCollectionPaginationDto
  page: number
  channelsByID: Record<string, ChannelDto>
  optimisticEnabled: ReadonlyMap<number, boolean>
  togglingGroupIDs: ReadonlySet<number>
  copyingGroupIDs: ReadonlySet<number>
  onPageChange: (page: number) => void
  onPrefetchDetail: (groupId: number) => void
  onToggleEnabled: (group: GroupCollectionItemDto, next: boolean) => void
  onCopy: (group: GroupCollectionItemDto) => void
}

export function GroupCollectionTable({
  items,
  pagination,
  page,
  channelsByID,
  optimisticEnabled,
  togglingGroupIDs,
  copyingGroupIDs,
  onPageChange,
  onPrefetchDetail,
  onToggleEnabled,
  onCopy,
}: GroupCollectionTableProps) {
  const t = useT()
  const intl = useIntl()
  const navigate = useNavigate()
  const showScrollHint = useMediaQuery('(max-width: 1360px)')
  const narrowViewport = useMediaQuery('(max-width: 680px)')

  function channelName(channelID: string): string {
    return channelsByID[channelID]?.name ?? channelID
  }

  const paginationPlugin = useTablePagination<GroupRow>({
    page,
    onPageChange,
    totalItems: pagination.total_items,
    totalPages: pagination.total_pages,
    pageSize: pagination.page_size,
  })
  const stickyPlugin = useTableStickyColumns<GroupRow>({
    startKeys: ['group'],
    endKeys: narrowViewport ? [] : ['actions'],
  })

  const columns: TableColumn<GroupRow>[] = useMemo(
    () => [
      {
        key: 'group',
        header: t('groups.collection.columns.group'),
        width: narrowViewport ? pixel(120) : proportional(1.3, { minWidth: 120 }),
        renderCell: (group): ReactNode => (
          <RouteLink
            to={groupDetailHref(group.id)}
            aria-label={t('groups.collection.openDetail', { name: group.name })}
            title={group.name}
            onPointerEnter={() => onPrefetchDetail(group.id)}
            onFocus={() => onPrefetchDetail(group.id)}
          >
            <Text as="span" weight="semibold" color="accent" maxLines={narrowViewport ? undefined : 1}>
              {group.name}
            </Text>
          </RouteLink>
        ),
      },
      {
        key: 'status',
        header: t('groups.collection.columns.status'),
        width: pixel(146),
        renderCell: (group): ReactNode => (
          <HStack as="span" align="center" gap={2}>
            <Switch
              value={groupEnabled(group, optimisticEnabled)}
              isDisabled={togglingGroupIDs.has(group.id)}
              label={t('groups.collection.toggleEnabled', { name: group.name })}
              isLabelHidden
              onChange={(next) => onToggleEnabled(group, next)}
            />
            <Badge
              variant={statusBadgeVariant(group.status)}
              label={t(statusLabelIds[group.status])}
            />
          </HStack>
        ),
      },
      {
        key: 'channel',
        header: t('groups.collection.columns.channel'),
        width: proportional(1.5, { minWidth: 168 }),
        renderCell: (group): ReactNode => {
          const channel = channelsByID[group.channel_id]
          return (
            <VStack as="span" gap={0.5}>
              <HStack as="span" align="center" wrap="wrap" gap={1.5}>
                {channel !== undefined && <ChannelIcon icon={channel.icon} mark={channel.mark} />}
                <Text as="span" weight="semibold" maxLines={1}>
                  {channelName(group.channel_id)}
                </Text>
              </HStack>
              {group.provider_url !== null && (
                <Link
                  href={group.provider_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  label={t('group.openProviderUrl', { url: group.provider_url })}
                >
                  <HStack as="span" align="center" gap={1}>
                    <Icon icon={ExternalLink} size="xsm" />
                    <Text as="span" type="supporting" color="secondary">
                      {t('group.settings.base.providerUrl')}
                    </Text>
                  </HStack>
                </Link>
              )}
            </VStack>
          )
        },
      },
      {
        key: 'site-balance',
        header: t('groups.collection.siteBalance'),
        width: pixel(112),
        renderCell: (group): ReactNode => {
          const site = group.site_info
          if (!site) return '—'
          if (site.remaining_amount !== null)
            return (
              <VStack as="span" gap={0.5}>
                <Text as="span" weight="semibold">
                  {site.currency_symbol}
                  {site.remaining_amount.toFixed(2)}
                </Text>
                {site.status === 'error' ? (
                  <Badge variant="warning" label={t('groups.collection.siteStale')} />
                ) : site.fetched_at_ms !== null ? (
                  <Text as="span" type="supporting" color="secondary">
                    <time dateTime={new Date(site.fetched_at_ms).toISOString()}>
                      {intl.formatDate(site.fetched_at_ms, {
                        dateStyle: 'short',
                        timeStyle: 'short',
                      })}
                    </time>
                  </Text>
                ) : null}
              </VStack>
            )
          if (site.status === 'pending') return t('groups.collection.sitePending')
          if (site.status === 'error') return t('groups.collection.siteError')
          return '—'
        },
      },
      {
        key: 'site-ratio',
        header: t('groups.collection.siteRatio'),
        width: pixel(144),
        renderCell: (group): ReactNode => {
          const site = group.site_info
          if (!site) return '—'
          if (site.group_ratio === null && !site.effective_group)
            return site.status === 'error' ? t('groups.collection.siteError') : '—'
          return (
            <VStack as="span" gap={0.5}>
              <Text as="span" weight="semibold">
                {site.group_ratio !== null ? `${formatGroupRatio(site.group_ratio)}x` : '—'}
              </Text>
              {site.effective_group && (
                <Text as="span" type="supporting" color="secondary">
                  {site.effective_group}
                </Text>
              )}
              {site.status === 'error' && (
                <Badge variant="warning" label={t('groups.collection.siteError')} />
              )}
            </VStack>
          )
        },
      },
      {
        key: 'models',
        header: (
          <Tooltip content={t('groups.collection.modelsHelp')}>
            <Text as="span" type="inherit" tabIndex={0}>
              {t('groups.collection.columns.models')}
            </Text>
          </Tooltip>
        ),
        width: pixel(88),
        align: 'end',
        renderCell: (group): ReactNode => (
          <HStack as="span" align="center" justify="end" gap={0.5}>
            <Tooltip
              content={t('groups.collection.modelsHelpValue', {
                client: intl.formatNumber(group.client_model_count),
                total: intl.formatNumber(group.model_count),
              })}
            >
              <Text as="span" weight="semibold" tabIndex={0}>
                {intl.formatNumber(group.client_model_count)}
              </Text>
            </Tooltip>
            <Text as="span" color="secondary">
              {' / '}
              {intl.formatNumber(group.model_count)}
            </Text>
          </HStack>
        ),
      },
      {
        key: 'credentialHealth',
        header: t('groups.collection.columns.credentialHealth'),
        width: proportional(1, { minWidth: 112 }),
        renderCell: (group): ReactNode => {
          const label =
            group.credential_configured && group.credential_status !== null
              ? t(`group.credentials.effective.${group.credential_status}`)
              : t('group.unified.noCredentials')
          return (
            <HStack as="span" align="center" gap={2}>
              <StatusDot
                variant={credentialDotVariant(group.credential_status, group.credential_configured)}
                label={label}
                aria-hidden="true"
              />
              <Text as="span" type="supporting" color="secondary" maxLines={1}>
                {label}
              </Text>
            </HStack>
          )
        },
      },
      {
        key: 'actions',
        header: t('groups.collection.columns.actions'),
        width: pixel(narrowViewport ? 232 : 168),
        align: 'end',
        renderCell: (group): ReactNode => (
          <HStack as="span" align="center" justify="end" gap={1}>
            <IconButton
              variant="ghost"
              size="sm"
              label={t('groups.collection.manageCredentialFor', { name: group.name })}
              icon={<Icon icon={KeyRound} size="sm" />}
              onClick={() =>
                void navigate({
                  to: groupDetailHref(group.id),
                  search: { tab: 'credentials' } as never,
                })
              }
            />
            <IconButton
              variant="ghost"
              size="sm"
              label={t('groups.collection.copyFor', { name: group.name })}
              icon={<Icon icon={Copy} size="sm" />}
              isLoading={copyingGroupIDs.has(group.id)}
              onClick={() => onCopy(group)}
            />
            <IconButton
              variant="ghost"
              size="sm"
              label={t('groups.collection.openDetail', { name: group.name })}
              icon={<Icon icon={ArrowRight} size="sm" />}
              href={groupDetailHref(group.id)}
            />
            <GroupDeleteDialog groupId={group.id} groupName={group.name} context="list" />
          </HStack>
        ),
      },
    ],
    // eslint-disable-next-line react-hooks/exhaustive-deps -- stable callbacks close over current state
    [
      t,
      intl,
      channelsByID,
      optimisticEnabled,
      togglingGroupIDs,
      copyingGroupIDs,
      narrowViewport,
      onPrefetchDetail,
      onToggleEnabled,
      onCopy,
    ],
  )

  return (
    <VStack gap={1} paddingBlockStart={1}>
      {showScrollHint && (
        <HStack align="center" gap={1.5}>
          <Icon icon={MoveHorizontal} size="sm" />
          <Text as="span" type="supporting" color="secondary">
            {t('groups.collection.scrollHint')}
          </Text>
        </HStack>
      )}
      <Table<GroupRow>
        data={items as GroupRow[]}
        columns={columns}
        density="compact"
        dividers="rows"
        hasHover
        textOverflow="truncate"
        aria-label={t('groups.collection.tableLabel')}
        rowIndexStart={(pagination.page - 1) * pagination.page_size + 1}
        rowCount={pagination.total_items}
        plugins={{
          pagination: paginationPlugin,
          sticky: stickyPlugin,
        }}
      />
    </VStack>
  )
}
