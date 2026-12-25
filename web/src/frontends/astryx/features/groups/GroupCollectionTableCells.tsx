import {
  Divider,
  HStack,
  Icon,
  IconButton,
  Link,
  ProgressBar,
  StatusDot,
  Switch,
  Text,
  Tooltip,
  VStack,
  pixel,
  proportional,
  type TableColumn,
} from '@astryxdesign/core'
import { useNavigate } from '@tanstack/react-router'
import { ArrowRight, Copy, ExternalLink, KeyRound } from 'lucide-react'
import { type ReactNode } from 'react'
import { useIntl } from 'react-intl'

import type { GroupCollectionItemDto } from '@shared/control/types'
import type { ChannelDto } from '@shared/control/resources/channels'

import { formatGroupRatio } from '@shared/domain/groups/settings/group-settings-patch'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { ChannelIcon } from '../../components/ChannelIcon'
import { GroupDeleteDialog } from './settings/GroupDeleteDialog'
import { groupDetailHref } from './group-detail-href'

export type GroupRow = GroupCollectionItemDto & Record<string, unknown>

export interface GroupCollectionColumnsContext {
  channelsByID: Record<string, ChannelDto>
  optimisticEnabled: ReadonlyMap<number, boolean>
  togglingGroupIDs: ReadonlySet<number>
  copyingGroupIDs: ReadonlySet<number>
  narrowViewport: boolean
  onPrefetchDetail: (groupId: number) => void
  onToggleEnabled: (group: GroupCollectionItemDto, next: boolean) => void
  onCopy: (group: GroupCollectionItemDto) => void
}

type VisualState = 'available' | 'unavailable' | 'cooldown' | 'disabled'

type DerivedState = {
  state: VisualState
  dotVariant: 'success' | 'error' | 'warning' | 'neutral'
  label: string
  sub: string | null
}

const SCOPE_SEGMENTS = new Set(['local', 'prod', 'staging', 'dev', 'test', 'relay'])

function splitGroupNamePrefix(name: string): { prefix: string; core: string } | null {
  const firstUnderscore = name.indexOf('_')
  if (firstUnderscore <= 0 || firstUnderscore === name.length - 1) return null
  const rest = name.slice(firstUnderscore + 1)
  const secondUnderscore = rest.indexOf('_')
  if (secondUnderscore > 0 && secondUnderscore < rest.length - 1) {
    const secondSegment = rest.slice(0, secondUnderscore).toLowerCase()
    if (SCOPE_SEGMENTS.has(secondSegment)) {
      const splitAt = firstUnderscore + 1 + secondUnderscore + 1
      return { prefix: name.slice(0, splitAt), core: name.slice(splitAt) }
    }
  }
  return { prefix: name.slice(0, firstUnderscore + 1), core: rest }
}

function groupEnabled(
  group: GroupCollectionItemDto,
  optimistic: ReadonlyMap<number, boolean>,
): boolean {
  return optimistic.get(group.id) ?? group.status !== 'disabled'
}

function deriveVisualState(
  group: GroupCollectionItemDto,
  enabled: boolean,
  t: ReturnType<typeof useT>,
): DerivedState {
  if (!enabled) {
    return {
      state: 'disabled',
      dotVariant: 'neutral',
      label: t('groups.collection.status.disabled'),
      sub: t('groups.collection.stateSub.disabled'),
    }
  }
  if (group.status === 'unavailable' || group.credential_status === 'blacklisted') {
    const sub =
      group.credential_status === 'blacklisted'
        ? t('groups.collection.stateSub.blacklisted')
        : group.model_count === 0
          ? t('groups.collection.stateSub.noModels')
          : t('groups.collection.stateSub.unavailable')
    return {
      state: 'unavailable',
      dotVariant: 'error',
      label: t('groups.collection.status.unavailable'),
      sub,
    }
  }
  if (group.credential_status === 'cooldown') {
    return {
      state: 'cooldown',
      dotVariant: 'warning',
      label: t('group.credentials.effective.cooldown'),
      sub: t('groups.collection.stateSub.cooldown'),
    }
  }
  return {
    state: 'available',
    dotVariant: 'success',
    label: t('groups.collection.status.available'),
    sub: null,
  }
}

function renderBillingCell(
  group: GroupCollectionItemDto,
  intl: ReturnType<typeof useIntl>,
  t: ReturnType<typeof useT>,
): ReactNode {
  const site = group.site_info
  if (!site) {
    return (
      <Text as="span" data-group-empty-dash="">
        —
      </Text>
    )
  }

  const hasAmount = site.remaining_amount !== null
  const hasRatio = site.group_ratio !== null
  const hasGroup = Boolean(site.effective_group)

  if (hasAmount || hasRatio || hasGroup) {
    const fullDate =
      site.fetched_at_ms !== null
        ? intl.formatDate(site.fetched_at_ms, { dateStyle: 'short', timeStyle: 'short' })
        : null
    const shortDate =
      site.fetched_at_ms !== null
        ? intl.formatDate(site.fetched_at_ms, {
            month: '2-digit',
            day: '2-digit',
            hour: '2-digit',
            minute: '2-digit',
            hour12: false,
          })
        : null

    return (
      <VStack as="span" align="end" gap={0.5} data-group-billing="" data-group-dim="">
        {hasAmount && (
          <HStack as="span" align="end" justify="end" gap={0.5} data-group-amount-line="">
            <Text as="span" data-group-currency="">
              {site.currency_symbol}
            </Text>
            <Text as="span" data-group-amount="">
              {intl.formatNumber(site.remaining_amount!, {
                minimumFractionDigits: 2,
                maximumFractionDigits: 2,
              })}
            </Text>
          </HStack>
        )}
        <HStack as="span" align="center" justify="end" gap={1} wrap="wrap" data-group-billing-meta="">
          {hasRatio && (
            <Text as="span" data-group-chip="ratio">
              {formatGroupRatio(site.group_ratio!)}x
            </Text>
          )}
          {site.effective_group && (
            <Text as="span" data-group-chip="">
              {site.effective_group}
            </Text>
          )}
          {site.status === 'error' ? (
            <Text as="span" data-group-chip="warning">
              {hasAmount ? t('groups.collection.siteStale') : t('groups.collection.siteError')}
            </Text>
          ) : shortDate !== null && fullDate !== null ? (
            <Text as="span" type="supporting" color="secondary" data-group-sync-time="">
              <time dateTime={new Date(site.fetched_at_ms!).toISOString()} title={fullDate}>
                {shortDate}
              </time>
            </Text>
          ) : null}
        </HStack>
      </VStack>
    )
  }

  if (site.status === 'pending') {
    return (
      <Text as="span" type="supporting" color="secondary" data-group-dim="">
        {t('groups.collection.sitePending')}
      </Text>
    )
  }
  if (site.status === 'error') {
    return (
      <HStack as="span" justify="end" data-group-dim="">
        <Text as="span" data-group-chip="warning">
          {t('groups.collection.siteError')}
        </Text>
      </HStack>
    )
  }
  return (
    <Text as="span" data-group-empty-dash="">
      —
    </Text>
  )
}

export function useGroupCollectionColumns({
  channelsByID,
  optimisticEnabled,
  togglingGroupIDs,
  copyingGroupIDs,
  narrowViewport,
  onPrefetchDetail,
  onToggleEnabled,
  onCopy,
}: GroupCollectionColumnsContext): TableColumn<GroupRow>[] {
  const t = useT()
  const intl = useIntl()
  const navigate = useNavigate()

  function channelName(channelID: string): string {
    return channelsByID[channelID]?.name ?? channelID
  }

  return [
    {
      key: 'group',
      header: t('groups.collection.columns.identity'),
      width: narrowViewport ? pixel(168) : proportional(1.85, { minWidth: 240 }),
      renderCell: (group): ReactNode => {
        const channel = channelsByID[group.channel_id]
        const nameParts = splitGroupNamePrefix(group.name)
        return (
          <HStack as="span" align="center" gap={3} data-group-identity="" data-group-dim="">
            {channel !== undefined && (
              <HStack as="span" align="center" justify="center" data-group-channel-emblem="">
                <ChannelIcon icon={channel.icon} mark={channel.mark} size={17} />
              </HStack>
            )}
            <VStack as="span" gap={0.5} data-group-id-copy="">
              <RouteLink
                to={groupDetailHref(group.id)}
                aria-label={t('groups.collection.openDetail', { name: group.name })}
                title={group.name}
                data-group-name-link=""
                onPointerEnter={() => onPrefetchDetail(group.id)}
                onFocus={() => onPrefetchDetail(group.id)}
              >
                <Text
                  as="span"
                  weight="semibold"
                  color="primary"
                  maxLines={narrowViewport ? undefined : 1}
                  data-group-name=""
                >
                  {nameParts !== null ? (
                    <>
                      <Text as="span" data-group-name-prefix="">
                        {nameParts.prefix}
                      </Text>
                      {nameParts.core}
                    </>
                  ) : (
                    group.name
                  )}
                </Text>
              </RouteLink>
              <HStack as="span" align="center" gap={1.5} data-group-meta="">
                <Text as="span" type="supporting" color="secondary" maxLines={1}>
                  {channelName(group.channel_id)}
                </Text>
                {group.provider_url !== null && (
                  <>
                    <Text as="span" aria-hidden="true" data-group-meta-sep="">
                      {''}
                    </Text>
                    <Link
                      href={group.provider_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      label={t('group.openProviderUrl', { url: group.provider_url })}
                      data-group-site-link=""
                    >
                      <HStack as="span" align="center" gap={0.5}>
                        <Text as="span" type="supporting" color="inherit">
                          {t('groups.collection.providerSiteShort')}
                        </Text>
                        <Icon icon={ExternalLink} size="xsm" />
                      </HStack>
                    </Link>
                  </>
                )}
              </HStack>
            </VStack>
          </HStack>
        )
      },
    },
    {
      key: 'state',
      header: t('groups.collection.columns.state'),
      width: proportional(1, { minWidth: 160 }),
      renderCell: (group): ReactNode => {
        const enabled = groupEnabled(group, optimisticEnabled)
        const derived = deriveVisualState(group, enabled, t)
        return (
          <HStack as="span" align="center" gap={2} data-group-state-cell="">
            <Switch
              size="sm"
              value={enabled}
              isDisabled={togglingGroupIDs.has(group.id)}
              label={t('groups.collection.toggleEnabled', { name: group.name })}
              isLabelHidden
              onChange={(next) => onToggleEnabled(group, next)}
            />
            <VStack as="span" gap={0.5} data-group-state={derived.state}>
              <HStack as="span" align="center" gap={1.5} data-group-status-pill={derived.state}>
                <StatusDot variant={derived.dotVariant} label={derived.label} aria-hidden="true" />
                <Text as="span" type="supporting" weight="medium" maxLines={1}>
                  {derived.label}
                </Text>
              </HStack>
              {derived.sub !== null && (
                <Text as="span" type="supporting" color="secondary" maxLines={1} data-group-state-sub="">
                  {derived.sub}
                </Text>
              )}
            </VStack>
          </HStack>
        )
      },
    },
    {
      key: 'billing',
      header: t('groups.collection.columns.billing'),
      width: pixel(184),
      align: 'end',
      renderCell: (group): ReactNode => renderBillingCell(group, intl, t),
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
      width: pixel(84),
      align: 'end',
      renderCell: (group): ReactNode => {
        const total = group.model_count
        const client = group.client_model_count
        const pct = total > 0 ? Math.round((client / total) * 100) : 0
        const barVariant = pct === 0 ? 'error' : pct < 100 ? 'warning' : 'success'
        const help = t('groups.collection.modelsHelpValue', {
          client: intl.formatNumber(client),
          total: intl.formatNumber(total),
        })
        return (
          <Tooltip content={help}>
            <VStack as="span" align="end" gap={1} tabIndex={0} data-group-models="" data-group-dim="">
              <HStack as="span" align="center" justify="end" gap={0.5} data-group-models-num="">
                <Text as="span" weight="semibold">
                  {intl.formatNumber(client)}
                </Text>
                <Text as="span" color="secondary">
                  {' / '}
                  {intl.formatNumber(total)}
                </Text>
              </HStack>
              <HStack as="span" data-group-model-meter="">
                <ProgressBar
                  value={client}
                  max={Math.max(total, 1)}
                  label={help}
                  isLabelHidden
                  variant={barVariant}
                />
              </HStack>
            </VStack>
          </Tooltip>
        )
      },
    },
    {
      key: 'actions',
      header: t('groups.collection.columns.actions'),
      width: pixel(narrowViewport ? 188 : 148),
      align: 'end',
      renderCell: (group): ReactNode => (
        <HStack as="span" align="center" justify="end" gap={0.5} data-group-actions="">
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
            data-group-action-primary=""
            label={t('groups.collection.openDetail', { name: group.name })}
            icon={<Icon icon={ArrowRight} size="sm" />}
            href={groupDetailHref(group.id)}
          />
          <HStack as="span" align="center" aria-hidden="true" data-group-action-sep="">
            <Divider orientation="vertical" />
          </HStack>
          <GroupDeleteDialog groupId={group.id} groupName={group.name} context="list" />
        </HStack>
      ),
    },
  ]
}
