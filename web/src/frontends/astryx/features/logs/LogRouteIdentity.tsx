import { Button, Code, Icon, Link, Stack, Text, Tooltip, useMediaQuery } from '@astryxdesign/core'
import { ArrowRight, ExternalLink } from 'lucide-react'

import type { ChannelDto } from '@shared/control/resources/channels'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { ChannelIcon } from '../../components/ChannelIcon'
import { deriveRouteIdentity, type RouteIdentityDerived } from './log-route-identity-model'

function groupDetailHref(id: number): string {
  return `${pagePath('groups')}/${id}`
}

export interface LogRouteIdentityProps {
  groupId: number | null
  groupName?: string | null
  providerUrl?: string | null
  channelId: string | null
  channel?: Pick<ChannelDto, 'name' | 'icon' | 'mark'> | null
  credentialId: number | null
  credentialName?: string | null
  /** 名称来源已就绪却查不到，即该实体已被删除。 */
  groupDeleted?: boolean
  /** 分组 options 未完成加载时保持维护入口关闭，但保留日志中的历史名称。 */
  groupResolved?: boolean
  credentialDeleted?: boolean
  appearance?: 'compact' | 'plain'
  /** 列表里点分组、凭据就地筛选；详情抽屉没有筛选上下文，保持纯展示。 */
  filterable?: boolean
  onFilterGroup?: (groupId: number) => void
  onFilterCredential?: (credentialId: number) => void
}

type RouteDerived = RouteIdentityDerived
type RouteTranslate = ReturnType<typeof useT>

function RouteAside({
  derived,
  channel,
  channelId,
  isCompact,
}: {
  derived: RouteDerived
  channel: LogRouteIdentityProps['channel']
  channelId: string | null
  isCompact: boolean
}) {
  if (derived.showsIcon) {
    return (
      <Stack
        as="span"
        align="center"
        justify="center"
        data-log-route-emblem=""
        aria-hidden="true"
      >
        <ChannelIcon icon={channel?.icon ?? ''} mark={channel?.mark ?? ''} size={15} />
      </Stack>
    )
  }
  if (channelId !== null) {
    return (
      <Text
        as="span"
        type={isCompact ? 'supporting' : 'inherit'}
        color="secondary"
        maxLines={isCompact ? 1 : undefined}
      >
        {derived.channelLabel}
      </Text>
    )
  }
  return null
}

function RouteCredential({
  derived,
  credentialId,
  isCompact,
  onFilterCredential,
}: {
  derived: RouteDerived
  credentialId: number | null
  isCompact: boolean
  onFilterCredential?: (credentialId: number) => void
}) {
  const content = derived.hasCredentialName ? (
    derived.credentialLabel
  ) : (
    <Code>{derived.credentialLabel}</Code>
  )
  if (derived.canFilterCredential) {
    return (
      <Button
        variant="ghost"
        size="sm"
        data-testid="log-route-identity__credential"
        label={derived.credentialAction}
        onClick={() => {
          if (credentialId !== null) onFilterCredential?.(credentialId)
        }}
      >
        {content}
      </Button>
    )
  }
  return (
    <Text
      as="span"
      type={isCompact ? 'supporting' : 'inherit'}
      color="secondary"
      maxLines={1}
      data-testid="log-route-identity__credential"
    >
      {content}
    </Text>
  )
}

function GroupName({
  derived,
  groupId,
  isCompact,
  onFilterGroup,
}: {
  derived: RouteDerived
  groupId: number | null
  isCompact: boolean
  onFilterGroup?: (groupId: number) => void
}) {
  const textType = isCompact ? (derived.hasGroupName ? 'body' : 'supporting') : 'inherit'
  const textColor = derived.hasGroupName ? undefined : 'secondary'
  const textWeight = derived.hasGroupName ? 'medium' : undefined
  if (derived.canFilterGroup) {
    return (
      <Button
        variant="ghost"
        size="sm"
        data-testid="log-route-identity__group"
        label={derived.groupAction}
        onClick={() => {
          if (groupId !== null) onFilterGroup?.(groupId)
        }}
      >
        {derived.groupLabel}
      </Button>
    )
  }
  return (
    <Text
      as="span"
      type={textType}
      color={textColor}
      weight={textWeight}
      maxLines={1}
      data-testid="log-route-identity__group"
    >
      {derived.groupLabel}
    </Text>
  )
}

function GroupLink({
  derived,
  groupId,
  touchTarget,
}: {
  derived: RouteDerived
  groupId: number | null
  touchTarget: boolean
}) {
  if (!derived.canOpenGroup) return null
  return (
    <RouteLink
      to={groupDetailHref(groupId!)}
      data-testid="log-route-identity__group-link"
      aria-label={derived.groupLinkAction}
      title={derived.groupLinkAction}
      onClick={(event) => event.stopPropagation()}
    >
      {touchTarget ? (
        <Stack as="span" width={44} height={44} align="center" justify="center">
          <Icon icon={ArrowRight} size="sm" />
        </Stack>
      ) : (
        <Icon icon={ArrowRight} size="sm" />
      )}
    </RouteLink>
  )
}

function ProviderLink({
  t,
  providerUrl,
  touchTarget,
}: {
  t: RouteTranslate
  providerUrl: string | null | undefined
  touchTarget: boolean
}) {
  if (!providerUrl) return null
  const providerLabel = t('monitor.logs.routeIdentity.openProviderUrl', {
    url: providerUrl,
  })
  return (
    <Tooltip content={providerLabel}>
      <Link
        data-testid="log-route-identity__provider"
        href={providerUrl}
        target="_blank"
        rel="noopener noreferrer"
        label={providerLabel}
        onClick={(event) => event.stopPropagation()}
      >
        {touchTarget ? (
          <Stack as="span" width={44} height={44} align="center" justify="center">
            <Icon icon={ExternalLink} size="xsm" />
          </Stack>
        ) : (
          <Icon icon={ExternalLink} size="xsm" />
        )}
      </Link>
    </Tooltip>
  )
}

/**
 * Route identity chain for a request log — classic LogRouteIdentity.vue.
 * Compact mode is the two-line list cell; `plain` is the drawer detail row.
 */
export function LogRouteIdentity({
  groupId,
  groupName,
  providerUrl,
  channelId,
  channel,
  credentialId,
  credentialName,
  groupDeleted = false,
  groupResolved = true,
  credentialDeleted = false,
  appearance = 'compact',
  filterable = false,
  onFilterGroup,
  onFilterCredential,
}: LogRouteIdentityProps) {
  const t = useT()
  const derived = deriveRouteIdentity(
    {
      groupId,
      groupName,
      providerUrl,
      channelId,
      channel,
      credentialId,
      credentialName,
      groupDeleted,
      groupResolved,
      credentialDeleted,
      appearance,
      filterable,
    },
    t,
  )
  const isCompact = appearance === 'compact'
  const isTouch = useMediaQuery('(max-width: 860px)')
  const hasAside = derived.showsIcon || channelId !== null
  const touchTarget = isCompact && isTouch
  return (
    // 抽屉里字段已完整展开，无需再提示。
    <Tooltip
      content={derived.routeTooltip}
      isEnabled={appearance !== 'plain' && derived.routeTooltip !== ''}
      placement="above"
      alignment="start"
    >
      {isCompact ? (
        <Stack
          as="span"
          direction="horizontal"
          align="center"
          gap={1.5}
          data-testid="log-route-identity"
          tabIndex={0}
          aria-label={derived.routeTooltip}
        >
          {hasAside && (
            <Stack as="span" maxWidth={64}>
              <RouteAside
                derived={derived}
                channel={channel}
                channelId={channelId}
                isCompact={isCompact}
              />
            </Stack>
          )}
          <Stack as="span" direction="vertical" gap={0.5} data-log-route-copy="">
            <Stack as="span" direction="horizontal" align="center" gap={1} data-log-route-top="">
              <GroupName
                derived={derived}
                groupId={groupId}
                isCompact={isCompact}
                onFilterGroup={onFilterGroup}
              />
              <Stack as="span" align="center" gap={0.5} data-log-route-links="">
                <GroupLink derived={derived} groupId={groupId} touchTarget={touchTarget} />
                <ProviderLink t={t} providerUrl={providerUrl} touchTarget={touchTarget} />
              </Stack>
            </Stack>
            {derived.credentialLabel !== '' && (
              <RouteCredential
                derived={derived}
                credentialId={credentialId}
                isCompact={isCompact}
                onFilterCredential={onFilterCredential}
              />
            )}
          </Stack>
        </Stack>
      ) : (
        <Stack
          as="span"
          direction="horizontal"
          wrap="wrap"
          align="center"
          gap={2}
          data-testid="log-route-identity"
        >
          {hasAside && (
            <RouteAside
              derived={derived}
              channel={channel}
              channelId={channelId}
              isCompact={isCompact}
            />
          )}
          <GroupName
            derived={derived}
            groupId={groupId}
            isCompact={isCompact}
            onFilterGroup={onFilterGroup}
          />
          <GroupLink derived={derived} groupId={groupId} touchTarget={false} />
          <ProviderLink t={t} providerUrl={providerUrl} touchTarget={false} />
          {derived.credentialLabel !== '' && (
            <RouteCredential
              derived={derived}
              credentialId={credentialId}
              isCompact={isCompact}
              onFilterCredential={onFilterCredential}
            />
          )}
        </Stack>
      )}
    </Tooltip>
  )
}
