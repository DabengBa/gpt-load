import type { ChannelDto } from '@shared/control/resources/channels'
import { formatRouteEntity } from '@shared/domain/monitor/log-format'
import type { MessageId } from '@shared/i18n/message-ids'

export type RouteTranslate = (id: MessageId, values?: Record<string, string | number>) => string

export interface RouteIdentityDerived {
  showsIcon: boolean
  channelLabel: string
  groupLabel: string
  credentialLabel: string
  hasGroupName: boolean
  hasCredentialName: boolean
  canFilterGroup: boolean
  canFilterCredential: boolean
  canOpenGroup: boolean
  routeTooltip: string
  groupAction: string
  credentialAction: string
  groupLinkAction: string
}

export function deriveRouteIdentity(
  params: {
    groupId: number | null
    groupName?: string | null
    providerUrl?: string | null
    channelId: string | null
    channel?: Pick<ChannelDto, 'name' | 'icon' | 'mark'> | null
    credentialId: number | null
    credentialName?: string | null
    groupDeleted?: boolean
    groupResolved?: boolean
    credentialDeleted?: boolean
    appearance?: 'compact' | 'plain'
    filterable?: boolean
  },
  t: RouteTranslate,
): RouteIdentityDerived {
  const {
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
    filterable = false,
  } = params
  const showsIcon = Boolean(channel?.mark)
  const channelLabel = channel?.name.trim() || channelId || '—'
  const deletedText = (id: number): string => t('monitor.logs.deletedRef', { id })
  const groupLabel =
    groupDeleted && groupId !== null
      ? deletedText(groupId)
      : formatRouteEntity({
          id: groupId,
          name: groupName,
          deleted: false,
          prefix: 'G',
          deletedText,
        })
  const credentialLabel =
    credentialId === null
      ? ''
      : formatRouteEntity({
          id: credentialId,
          name: credentialName,
          deleted: credentialDeleted,
          prefix: 'K',
          deletedText,
        })
  const hasGroupName = Boolean(groupName?.trim()) || groupDeleted
  const hasCredentialName = Boolean(credentialName?.trim()) || credentialDeleted
  const canFilterGroup = filterable && groupId !== null
  const canFilterCredential = filterable && credentialId !== null
  const canOpenGroup =
    groupResolved && groupId !== null && !groupDeleted && Boolean(groupName?.trim())
  const tooltipLines: string[] = []
  if (channelId !== null)
    tooltipLines.push(t('monitor.logs.routeIdentity.channel', { name: channelLabel }))
  if (groupId !== null)
    tooltipLines.push(t('monitor.logs.routeIdentity.group', { name: groupLabel }))
  if (credentialLabel !== '')
    tooltipLines.push(t('monitor.logs.routeIdentity.credential', { name: credentialLabel }))
  if (providerUrl) tooltipLines.push(t('monitor.logs.routeIdentity.provider', { url: providerUrl }))
  return {
    showsIcon,
    channelLabel,
    groupLabel,
    credentialLabel,
    hasGroupName,
    hasCredentialName,
    canFilterGroup,
    canFilterCredential,
    canOpenGroup,
    routeTooltip: tooltipLines.join('\n'),
    groupAction: t('monitor.logs.routeIdentity.filterGroup', { name: groupLabel }),
    credentialAction: t('monitor.logs.routeIdentity.filterCredential', { name: credentialLabel }),
    groupLinkAction: t('monitor.logs.routeIdentity.openGroup', { name: groupLabel }),
  }
}
