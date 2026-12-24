import * as stylex from '@stylexjs/stylex'
import { Button, Tooltip, Icon, Link, Text } from '@astryxdesign/core'
import { ArrowRight, ExternalLink } from 'lucide-react'

import type { ChannelDto } from '@shared/control/resources/channels'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { ChannelIcon } from '../../components/ChannelIcon'
import { deriveRouteIdentity } from './log-route-identity-model'

const styles = stylex.create({
  identity: {
    display: 'grid',
    minWidth: 0,
    gap: 2,
  },
  // compact：图标/渠道名在左列,分组行与凭据行在右列,长名互不挤压。
  identityCompact: {
    gridTemplateColumns: 'auto minmax(0, 1fr)',
    columnGap: 5,
    alignItems: 'center',
  },
  identityCompactSolo: {
    gridTemplateColumns: 'minmax(0, 1fr)',
  },
  asideCompact: {
    gridColumn: '1',
    gridRow: '1',
    maxWidth: 64,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  lineCompact: {
    gridColumn: '2',
    gridRow: '1',
  },
  credentialRow: {
    gridColumn: '2',
  },
  // 抽屉空间充裕，排成一行并跟随所在字段字号。
  identityPlain: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    rowGap: 4,
    columnGap: 8,
  },
  line: {
    display: 'flex',
    flexWrap: 'nowrap',
    minWidth: 0,
    alignItems: 'center',
    gap: 4,
  },
  linePlain: {
    display: 'contents',
  },
  icon: {
    display: 'inline-flex',
    flex: 'none',
    fontSize: 'var(--text-label-xs)',
  },
  channel: {
    flex: 'none',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  // 名称可任意长，一律省略；凭据独占一行，两者不挤压彼此。
  // （astryx reset 已给 button 补 font: inherit / color: inherit。）
  value: {
    display: 'block',
    minWidth: 0,
    overflow: 'hidden',
    borderWidth: 0,
    backgroundColor: 'transparent',
    padding: 0,
    // 行高须高于字号，否则悬停下划线被 overflow 裁掉。
    lineHeight: 1.5,
    textAlign: 'left',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  group: {
    flex: '1 1 auto',
    color: 'var(--color-text)',
    fontSize: 'var(--text-sm)',
    fontWeight: 560,
  },
  credential: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  credentialPlain: {
    color: 'var(--color-text-muted)',
  },
  code: {
    fontFamily: 'var(--font-mono)',
    fontVariantNumeric: 'tabular-nums',
  },
  groupCode: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  // Classic .filterable-value：平时跟随所在列的字色字号，只在悬停时点出可交互。
  filterable: {
    color: {
      default: null,
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-action)' },
    },
    textDecorationLine: {
      default: null,
      '@media (hover: hover)': { default: null, ':hover': 'underline' },
    },
    textUnderlineOffset: {
      default: null,
      '@media (hover: hover)': { default: null, ':hover': 2 },
    },
    cursor: 'pointer',
    borderRadius: { default: null, ':focus-visible': 'var(--radius-inner)' },
    outlineWidth: { default: null, ':focus-visible': 2 },
    outlineStyle: { default: null, ':focus-visible': 'solid' },
    outlineColor: { default: null, ':focus-visible': 'var(--color-focus)' },
    outlineOffset: { default: null, ':focus-visible': 2 },
  },
  actionIcon: {
    display: 'inline-flex',
    flex: 'none',
    alignItems: 'center',
    justifyContent: 'center',
    width: 'var(--control-compact)',
    height: 'var(--control-compact)',
    minWidth: 'var(--control-compact)',
    minHeight: 'var(--control-compact)',
    borderRadius: 'var(--radius-control)',
    color: {
      default: 'var(--color-text-faint)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-action)' },
    },
  },
  compactActionIcon: {
    width: { default: null, '@media (max-width: 860px)': 44 },
    height: { default: null, '@media (max-width: 860px)': 44 },
    minWidth: { default: null, '@media (max-width: 860px)': 44 },
    minHeight: { default: null, '@media (max-width: 860px)': 44 },
  },
  groupLink: {
    color: { ':focus-visible': 'var(--color-action)' },
  },
  // plain：图标、渠道名、分组、凭据跟随所在字段字号。
  inheritSize: {
    fontSize: 'inherit',
  },
})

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

import type { RouteIdentityDerived } from './log-route-identity-model'

type RouteDerived = RouteIdentityDerived
type RouteTranslate = ReturnType<typeof useT>

function RouteAside({
  derived,
  channel,
  channelId,
  isCompact,
  hasAside,
}: {
  derived: RouteDerived
  channel: LogRouteIdentityProps['channel']
  channelId: string | null
  isCompact: boolean
  hasAside: boolean
}) {
  if (derived.showsIcon) {
    return (
      <Text as="span" type="inherit"
        xstyle={[styles.icon,
          isCompact && hasAside && styles.asideCompact,
          !isCompact && styles.inheritSize]}
      >
        <ChannelIcon icon={channel?.icon ?? ''} mark={channel?.mark ?? ''} />
      </Text>
    )
  }
  if (channelId !== null) {
    return (
      <Text as="span" type="inherit"
        xstyle={[styles.channel,
          isCompact && hasAside && styles.asideCompact,
          !isCompact && styles.inheritSize]}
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
  onFilterCredential,
}: {
  derived: RouteDerived
  credentialId: number | null
  onFilterCredential?: (credentialId: number) => void
}) {
  if (derived.canFilterCredential) {
    return (
      <Button
        variant="ghost"
        size="sm"
        xstyle={[...derived.credentialChipStyle, styles.filterable]}
        data-testid="log-route-identity__credential"
        label={derived.credentialAction}
        onClick={() => {
          if (credentialId !== null) onFilterCredential?.(credentialId)
        }}
      >
        {derived.credentialLabel}
      </Button>
    )
  }
  return (
    <Text as="span" type="inherit"
      data-testid="log-route-identity__credential"
      xstyle={derived.credentialChipStyle}
    >
      {derived.credentialLabel}
    </Text>
  )
}

function GroupName({
  derived,
  groupId,
  onFilterGroup,
}: {
  derived: RouteDerived
  groupId: number | null
  onFilterGroup?: (groupId: number) => void
}) {
  if (derived.canFilterGroup) {
    return (
      <Button
        variant="ghost"
        size="sm"
        xstyle={[...derived.groupChipStyle, styles.filterable]}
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
    <Text as="span" type="inherit" data-testid="log-route-identity__group" xstyle={derived.groupChipStyle}>
      {derived.groupLabel}
    </Text>
  )
}

function GroupLink({
  derived,
  groupId,
  isCompact,
}: {
  derived: RouteDerived
  groupId: number | null
  isCompact: boolean
}) {
  if (!derived.canOpenGroup) return null
  return (
    <RouteLink
      to={groupDetailHref(groupId!)}
      data-testid="log-route-identity__group-link"
      {...stylex.props(styles.actionIcon, isCompact && styles.compactActionIcon, styles.groupLink)}
      aria-label={derived.groupLinkAction}
      title={derived.groupLinkAction}
      onClick={(event) => event.stopPropagation()}
    >
      <Icon icon={ArrowRight} size="sm" />
    </RouteLink>
  )
}

function ProviderLink({
  t,
  isCompact,
  providerUrl,
}: {
  t: RouteTranslate
  isCompact: boolean
  providerUrl: string | null | undefined
}) {
  if (!providerUrl) return null
  const providerLabel = t('monitor.logs.routeIdentity.openProviderUrl', {
    url: providerUrl,
  })
  return (
    <Tooltip content={providerLabel}>
      <Link
        data-testid="log-route-identity__provider"
        xstyle={[styles.actionIcon, isCompact && styles.compactActionIcon]}
        href={providerUrl}
        target="_blank"
        rel="noopener noreferrer"
        label={providerLabel}
        onClick={(event) => event.stopPropagation()}
      >
        <Icon icon={ExternalLink} size="xsm" />
      </Link>
    </Tooltip>
  )
}

function RouteLine({
  derived,
  groupId,
  providerUrl,
  isCompact,
  hasAside,
  t,
  onFilterGroup,
}: {
  derived: RouteDerived
  groupId: number | null
  providerUrl: string | null | undefined
  isCompact: boolean
  hasAside: boolean
  t: RouteTranslate
  onFilterGroup?: (groupId: number) => void
}) {
  return (
    <Text as="span" type="inherit"
      xstyle={[styles.line,
        isCompact && hasAside && styles.lineCompact,
        !isCompact && styles.linePlain]}
    >
      <GroupName derived={derived} groupId={groupId} onFilterGroup={onFilterGroup} />
      <GroupLink derived={derived} groupId={groupId} isCompact={isCompact} />
      <ProviderLink t={t} isCompact={isCompact} providerUrl={providerUrl} />
    </Text>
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
    styles,
  )
  const isCompact = appearance === 'compact'
  const hasAside = derived.showsIcon || channelId !== null
  return (
    // 抽屉里字段已完整展开，无需再提示。
    <Tooltip
      content={derived.routeTooltip}
      isEnabled={appearance !== 'plain' && derived.routeTooltip !== ''}
      placement="above"
      alignment="start"
    >
      <Text as="span" type="inherit"
        data-testid="log-route-identity"
        tabIndex={isCompact ? 0 : undefined}
        aria-label={isCompact ? derived.routeTooltip : undefined}
        xstyle={[styles.identity,
          isCompact
            ? hasAside
              ? styles.identityCompact
              : styles.identityCompactSolo
            : styles.identityPlain]}
      >
        <RouteAside
          derived={derived}
          channel={channel}
          channelId={channelId}
          isCompact={isCompact}
          hasAside={hasAside}
        />
        <RouteLine
          derived={derived}
          groupId={groupId}
          providerUrl={providerUrl}
          isCompact={isCompact}
          hasAside={hasAside}
          t={t}
          onFilterGroup={onFilterGroup}
        />
        {derived.credentialLabel !== '' && (
          <RouteCredential
            derived={derived}
            credentialId={credentialId}
            onFilterCredential={onFilterCredential}
          />
        )}
      </Text>
    </Tooltip>
  )
}
