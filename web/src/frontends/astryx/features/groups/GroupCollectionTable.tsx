import * as stylex from '@stylexjs/stylex'
import {
  Badge,
  IconButton,
  Link,
  Switch,
  Table,
  Tooltip,
  pixel,
  proportional,
  useTablePagination,
  useTableStickyColumns,
  type TableColumn,
  Icon,
  Stack,
  Text,
} from '@astryxdesign/core'
import type { TablePlugin } from '@astryxdesign/core/Table'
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

const styles = stylex.create({
  tableSurface: {
    backgroundColor: 'var(--color-surface)',
  },
  tableBodyRow: {
    backgroundColor: {
      default: 'var(--color-surface)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
  },
  tableHeaderRow: {
    backgroundColor: 'var(--color-surface-sunken)',
  },
  tableBodyCell: {
    // Sticky cells must paint the same opaque background as the row under them.
    backgroundColor: 'inherit',
  },
  tableHeaderCell: {
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-secondary)',
    fontFamily: 'var(--font-family-body)',
    fontSize: 'var(--text-label-size)',
    fontWeight: 'var(--font-weight-semibold)',
    letterSpacing: 'normal',
    textTransform: 'none',
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border)',
  },
  tableWrap: {
    marginTop: 'var(--space-1)',
    minWidth: 0,
  },
  scrollHint: {
    display: { default: 'none', '@media (max-width: 680px)': 'flex' },
    alignItems: { default: null, '@media (max-width: 680px)': 'center' },
    gap: { default: null, '@media (max-width: 680px)': 6 },
    marginBottom: { default: null, '@media (max-width: 680px)': 'var(--space-1)' },
    color: { default: null, '@media (max-width: 680px)': 'var(--color-text-muted)' },
    fontSize: { default: null, '@media (max-width: 680px)': 'var(--text-sm)' },
  },
  nameCell: {
    minWidth: 0,
  },
  nameLink: {
    color: 'var(--color-action)',
    fontWeight: 600,
    textDecoration: {
      default: 'none',
      '@media (hover: hover)': { default: null, ':hover': 'underline' },
    },
    display: 'inline-block',
    maxWidth: '100%',
    overflow: { default: 'hidden', '@media (max-width: 680px)': 'visible' },
    textOverflow: { default: 'ellipsis', '@media (max-width: 680px)': 'clip' },
    whiteSpace: { default: 'nowrap', '@media (max-width: 680px)': 'normal' },
    overflowWrap: { default: 'normal', '@media (max-width: 680px)': 'anywhere' },
    verticalAlign: 'bottom',
    textUnderlineOffset: 3,
  },
  statusCell: {
    display: 'flex',
    alignItems: 'center',
    gap: 10,
  },
  channelCell: {
    display: 'flex',
    flexDirection: 'column',
    gap: 2,
    minWidth: 0,
  },
  channelHeading: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 6,
    minWidth: 0,
    flexWrap: 'wrap',
  },
  channelName: {
    fontWeight: 600,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  providerLink: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    textDecoration: 'none',
  },
  siteMetric: {
    display: 'inline-flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: 'var(--space-0-5)',
    minWidth: 0,
    maxWidth: '100%',
    fontVariantNumeric: 'tabular-nums',
  },
  siteValue: { fontWeight: 600, overflowWrap: 'anywhere' },
  siteMeta: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    overflowWrap: 'anywhere',
  },
  modelCount: {
    fontVariantNumeric: 'tabular-nums',
    fontWeight: 600,
  },
  modelTotal: {
    color: 'var(--color-text-muted)',
    fontWeight: 400,
  },
  credentialCell: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    minWidth: 0,
    maxWidth: '100%',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  credentialDot: {
    width: 8,
    height: 8,
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-neutral-fg)',
    flexShrink: 0,
  },
  credentialDotSuccess: { backgroundColor: 'var(--color-success)' },
  credentialDotDanger: { backgroundColor: 'var(--color-danger)' },
  credentialDotWarning: { backgroundColor: 'var(--color-warning)' },
  actionsCell: {
    display: 'flex',
    alignItems: 'center',
    gap: 4,
    justifyContent: 'flex-end',
  },
})

function groupEnabled(
  group: GroupCollectionItemDto,
  optimistic: ReadonlyMap<number, boolean>,
): boolean {
  return optimistic.get(group.id) ?? group.status !== 'disabled'
}

function statusBadgeVariant(status: GroupCollectionStatus): 'success' | 'error' | 'neutral' {
  return status === 'available' ? 'success' : status === 'unavailable' ? 'error' : 'neutral'
}

function credentialDotStyle(status: CredentialStatus | null, configured: boolean) {
  if (configured && status === 'available') return styles.credentialDotSuccess
  if (status === 'blacklisted') return styles.credentialDotDanger
  if (status === 'cooldown') return styles.credentialDotWarning
  return undefined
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

/**
 * The collection table: column contract, per-row affordances and the two table
 * plugins. Row-scoped state comes in as props so the page above owns the
 * mutations and this stays a pure projection of server data.
 */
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
  const narrowViewport = useMediaQuery('(max-width: 680px)')

  function channelName(channelID: string): string {
    return channelsByID[channelID]?.name ?? channelID
  }

  // Sorting is intentionally controlled by the single directionless server
  // sort selector. The table must not advertise a second click direction that
  // the API cannot represent.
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
        width: narrowViewport ? pixel(120) : proportional(1.3),
        renderCell: (group): ReactNode => (
          <Text as="span" type="inherit" xstyle={styles.nameCell}>
            <RouteLink
              to={groupDetailHref(group.id)}
              {...stylex.props(styles.nameLink)}
              aria-label={t('groups.collection.openDetail', { name: group.name })}
              title={group.name}
              onPointerEnter={() => onPrefetchDetail(group.id)}
              onFocus={() => onPrefetchDetail(group.id)}
            >
              {group.name}
            </RouteLink>
          </Text>
        ),
      },
      {
        key: 'status',
        header: t('groups.collection.columns.status'),
        width: pixel(180),
        renderCell: (group): ReactNode => (
          <Text as="span" type="inherit" xstyle={styles.statusCell}>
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
          </Text>
        ),
      },
      {
        key: 'channel',
        header: t('groups.collection.columns.channel'),
        width: proportional(1.4),
        renderCell: (group): ReactNode => {
          const channel = channelsByID[group.channel_id]
          return (
            <Text as="span" type="inherit" xstyle={styles.channelCell}>
              <Text as="span" type="inherit" xstyle={styles.channelHeading}>
                {channel !== undefined && <ChannelIcon icon={channel.icon} mark={channel.mark} />}
                <Text as="span" type="inherit" maxLines={1} xstyle={styles.channelName}>
                  {channelName(group.channel_id)}
                </Text>
              </Text>
              {group.provider_url !== null && (
                <Link
                  xstyle={styles.providerLink}
                  href={group.provider_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  label={t('group.openProviderUrl', { url: group.provider_url })}
                >
                  <Icon icon={ExternalLink} size="xsm" />
                  <Text as="span" type="inherit">
                    {t('group.settings.base.providerUrl')}
                  </Text>
                </Link>
              )}
            </Text>
          )
        },
      },
      {
        key: 'site-balance',
        header: t('groups.collection.siteBalance'),
        width: pixel(170),
        renderCell: (group): ReactNode => {
          const site = group.site_info
          if (!site) return '—'
          if (site.remaining_amount !== null)
            return (
              <Text as="span" type="inherit" xstyle={styles.siteMetric}>
                <Text as="span" type="inherit" xstyle={styles.siteValue}>
                  {site.currency_symbol}
                  {site.remaining_amount.toFixed(2)}
                </Text>
                {site.status === 'error' ? (
                  <Badge variant="warning" label={t('groups.collection.siteStale')} />
                ) : site.fetched_at_ms !== null ? (
                  <time
                    {...stylex.props(styles.siteMeta)}
                    dateTime={new Date(site.fetched_at_ms).toISOString()}
                  >
                    {intl.formatDate(site.fetched_at_ms, {
                      dateStyle: 'short',
                      timeStyle: 'short',
                    })}
                  </time>
                ) : null}
              </Text>
            )
          if (site.status === 'pending') return t('groups.collection.sitePending')
          if (site.status === 'error') return t('groups.collection.siteError')
          return '—'
        },
      },
      {
        key: 'site-ratio',
        header: t('groups.collection.siteRatio'),
        width: pixel(160),
        renderCell: (group): ReactNode => {
          const site = group.site_info
          if (!site) return '—'
          if (site.group_ratio === null && !site.effective_group)
            return site.status === 'error' ? t('groups.collection.siteError') : '—'
          return (
            <Text as="span" type="inherit" xstyle={styles.siteMetric}>
              <Text as="span" type="inherit" xstyle={styles.siteValue}>
                {site.group_ratio !== null ? `${formatGroupRatio(site.group_ratio)}x` : '—'}
              </Text>
              {site.effective_group && (
                <Text as="span" type="inherit" xstyle={styles.siteMeta}>
                  {site.effective_group}
                </Text>
              )}
              {site.status === 'error' && (
                <Badge variant="warning" label={t('groups.collection.siteError')} />
              )}
            </Text>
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
        width: pixel(130),
        align: 'end',
        renderCell: (group): ReactNode => (
          <Text as="span" type="inherit" xstyle={styles.modelCount}>
            <Tooltip
              content={t('groups.collection.modelsHelpValue', {
                client: intl.formatNumber(group.client_model_count),
                total: intl.formatNumber(group.model_count),
              })}
            >
              <Text as="span" type="inherit" tabIndex={0}>
                {intl.formatNumber(group.client_model_count)}
              </Text>
            </Tooltip>
            <Text as="span" type="inherit" xstyle={styles.modelTotal}>
              {' / '}
              {intl.formatNumber(group.model_count)}
            </Text>
          </Text>
        ),
      },
      {
        key: 'credentialHealth',
        header: t('groups.collection.columns.credentialHealth'),
        width: proportional(narrowViewport ? 1.2 : 1),
        renderCell: (group): ReactNode => (
          <Text as="span" type="inherit" xstyle={styles.credentialCell}>
            <Stack
              as="span"
              xstyle={[
                styles.credentialDot,
                credentialDotStyle(group.credential_status, group.credential_configured),
              ]}
              aria-hidden="true"
            />
            {group.credential_configured && group.credential_status !== null
              ? t(`group.credentials.effective.${group.credential_status}`)
              : t('group.unified.noCredentials')}
          </Text>
        ),
      },
      {
        key: 'actions',
        header: t('groups.collection.columns.actions'),
        width: pixel(narrowViewport ? 260 : 212),
        align: 'end',
        renderCell: (group): ReactNode => (
          <Text as="span" type="inherit" xstyle={styles.actionsCell}>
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
          </Text>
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
    <Text as="div" type="inherit" display="block" xstyle={styles.tableWrap}>
      <Text as="div" type="inherit" display="block" xstyle={styles.scrollHint}>
        <Icon icon={MoveHorizontal} size="sm" />
        <Text as="span" type="inherit">
          {t('groups.collection.scrollHint')}
        </Text>
      </Text>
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
          appearance: collectionAppearance,
        }}
      />
    </Text>
  )
}

const collectionAppearance: TablePlugin<GroupRow> = {
  rowModel: 'flat',
  transformTable: (props) => ({ ...props, xstyle: [...props.xstyle, styles.tableSurface] }),
  transformHeaderRow: (props) => ({ ...props, xstyle: [...props.xstyle, styles.tableHeaderRow] }),
  transformHeaderCell: (props) => ({ ...props, xstyle: [...props.xstyle, styles.tableHeaderCell] }),
  transformBodyRow: (props) => ({ ...props, xstyle: [...props.xstyle, styles.tableBodyRow] }),
  transformBodyCell: (props) => ({ ...props, xstyle: [...props.xstyle, styles.tableBodyCell] }),
}
