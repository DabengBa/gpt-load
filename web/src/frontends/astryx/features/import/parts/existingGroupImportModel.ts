import { ApiError } from '@shared/http/errors'
import type { MutationOutcome } from '@shared/control/mutation-outcome'
import type { ChannelDto } from '@shared/control/resources/channels'
import type { GroupOptionDto } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import { parsePositiveRouteInteger } from '@shared/routing/route-query'
import { groupModelListURL } from './groupModelListURL'

export const selectorPlaceholder = '__select_group__'

export function operationNotice(outcome: MutationOutcome<unknown> | null): {
  noticeKey: MessageId | ''
  resourceIdentity: string
} {
  if (!outcome) return { noticeKey: '', resourceIdentity: '' }
  if (outcome.kind === 'reconciling') {
    return { noticeKey: 'import.operation.reconciling', resourceIdentity: '' }
  }
  if (outcome.kind === 'indeterminate') {
    return { noticeKey: 'import.operation.indeterminate', resourceIdentity: '' }
  }
  if (outcome.kind === 'failed' && outcome.reason === 'retryable-precondition') {
    return { noticeKey: 'import.operation.waiting', resourceIdentity: '' }
  }
  if (outcome.kind === 'failed' && outcome.reason === 'expired-known') {
    return { noticeKey: 'import.operation.expired', resourceIdentity: outcome.resource_identity }
  }
  return { noticeKey: '', resourceIdentity: '' }
}

export function readRouteGroupID(rawSearch: SharedRouteQuery): number | undefined {
  return Object.prototype.hasOwnProperty.call(rawSearch, 'group_id')
    ? parsePositiveRouteInteger(rawSearch.group_id)
    : undefined
}

export function findSelectedChannel(
  selectedGroup: GroupOptionDto | null,
  channels: ChannelDto[] | undefined,
): ChannelDto | null {
  const channelID = selectedGroup?.channel_id
  return channelID ? (channels?.find((channel) => channel.channel_id === channelID) ?? null) : null
}

export function selectedGroupModelListURL(
  selectedGroup: GroupOptionDto | null,
  selectedChannel: ChannelDto | null,
): string | null {
  return groupModelListURL(selectedGroup, selectedChannel)
}

export function groupSelectOptions(
  groups: GroupOptionDto[],
  translate: (id: 'import.existing.groupOption', values: { id: number; name: string }) => string,
): { value: string; label: string }[] {
  return groups.map((group) => ({
    value: String(group.id),
    label: translate('import.existing.groupOption', { id: group.id, name: group.name }),
  }))
}

export function isRejectedValidationError(cause: unknown): cause is ApiError {
  return cause instanceof ApiError && cause.code === 'VALIDATION_FAILED'
}
