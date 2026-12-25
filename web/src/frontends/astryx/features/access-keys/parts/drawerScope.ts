import type { AccessKeyFiltersDto, AccessProtocol, GroupOptionDto } from '@shared/control/types'
import type { ChannelDto } from '@shared/control/resources/channels'
import {
  buildAccessKeyModelOptions,
  buildAccessKeyProtocolCandidates,
} from '@shared/domain/access-keys/access-key-options'
import {
  materializeAccessKeyFilters,
  validateAccessKeyScope,
  type AccessKeyScopeDimension,
  type AccessKeyScopeMode,
  type GroupCatalogState,
} from '@shared/domain/access-keys/access-key-scope'
import type { MessageId } from '@shared/i18n/message-ids'

import type { useT } from '../../../app/i18n'
import type { AccessKeyScopeOption } from '../AccessKeyScopeEditor'

export interface DrawerScopeInput {
  t: ReturnType<typeof useT>
  draftFilters: AccessKeyFiltersDto
  draftScopeModes: Record<AccessKeyScopeDimension, AccessKeyScopeMode>
  baseFilters: AccessKeyFiltersDto | null
  groups: readonly GroupOptionDto[]
  channels: readonly ChannelDto[]
  groupCatalogState: GroupCatalogState
}

export interface DrawerScopeState {
  groupProtocolMismatch: boolean
  modelMismatch: boolean
  groupOptions: AccessKeyScopeOption[]
  protocolOptions: AccessProtocol[]
  modelOptions: AccessKeyScopeOption[]
  feedbackKey: MessageId | ''
  saveBlockerKey: MessageId | ''
}

function deriveScopeFeedback(
  input: DrawerScopeInput,
  groupProtocolMismatch: boolean,
): MessageId | '' {
  const { draftFilters, draftScopeModes, groupCatalogState } = input
  if (groupProtocolMismatch) return 'accessKeys.drawer.groupProtocolMismatch'
  if (
    validateAccessKeyScope({
      base: input.baseFilters,
      filters: draftFilters,
      modes: draftScopeModes,
      groupCatalog: { state: groupCatalogState, ids: input.groups.map(({ id }) => id) },
    })
  ) {
    return ''
  }
  const effective = materializeAccessKeyFilters(draftFilters, draftScopeModes)
  const hasEmptyRestrictedDimension = (['groups', 'protocols', 'models'] as const).some(
    (dimension) => draftScopeModes[dimension] === 'restricted' && effective[dimension].length === 0,
  )
  if (hasEmptyRestrictedDimension) return 'accessKeys.drawer.scopeIncomplete'
  if (groupCatalogState === 'loading' || groupCatalogState === 'error') {
    return 'accessKeys.drawer.groupScopeUnavailable'
  }
  if (groupCatalogState === 'stale') return 'accessKeys.drawer.staleGroupScopeInvalid'
  return 'accessKeys.drawer.scopeIncomplete'
}

const saveBlockerByFeedback: Partial<Record<MessageId, MessageId>> & { '': '' } = {
  '': '',
  'accessKeys.drawer.groupProtocolMismatch': 'accessKeys.drawer.saveBlockedGroupProtocol',
  'accessKeys.drawer.groupScopeUnavailable': 'accessKeys.drawer.saveBlockedGroupUnavailable',
  'accessKeys.drawer.staleGroupScopeInvalid': 'accessKeys.drawer.saveBlockedStaleScope',
  'accessKeys.drawer.scopeIncomplete': 'accessKeys.drawer.saveBlockedScope',
}

export function deriveDrawerScope(input: DrawerScopeInput): DrawerScopeState {
  const { t, draftFilters, draftScopeModes, baseFilters, groups, channels, groupCatalogState } =
    input
  const selectedGroupIDs = draftScopeModes.groups === 'restricted' ? draftFilters.groups : []
  const supportedProtocolOptions = buildAccessKeyProtocolCandidates(
    [...groups],
    [...channels],
    selectedGroupIDs,
  )
  const supportedProtocolSet = new Set(supportedProtocolOptions)
  const catalogModelOptions = buildAccessKeyModelOptions([...groups], [], selectedGroupIDs)
  const catalogModelSet = new Set(catalogModelOptions)
  const protocolOptions = supportedProtocolOptions
  const modelOptions = buildAccessKeyModelOptions(
    [...groups],
    draftFilters.models,
    selectedGroupIDs,
  ).map((model) => ({
    value: model,
    label: model,
    description: catalogModelSet.has(model)
      ? undefined
      : t('accessKeys.drawer.modelCustomUnavailable'),
  }))
  const groupProtocolMismatch =
    groupCatalogState !== 'loading' &&
    groupCatalogState !== 'error' &&
    draftScopeModes.groups === 'restricted' &&
    draftScopeModes.protocols === 'restricted' &&
    !draftFilters.protocols.some((protocol) => supportedProtocolSet.has(protocol))
  const modelMismatch =
    draftScopeModes.models === 'restricted' &&
    draftFilters.models.some((model) => !catalogModelSet.has(model))
  const baseGroupSet = new Set(baseFilters?.groups ?? [])
  const groupOptions: AccessKeyScopeOption[] = groups.map((group) => ({
    value: group.id,
    label: group.name,
    disabled: groupCatalogState === 'stale' && !baseGroupSet.has(group.id),
  }))
  const known = new Set(groups.map(({ id }) => id))
  for (const id of draftFilters.groups) {
    if (!known.has(id)) {
      groupOptions.push({ value: id, label: t('accessKeys.drawer.unknownGroup'), disabled: false })
    }
  }
  const feedbackKey = deriveScopeFeedback(input, groupProtocolMismatch)
  const saveBlockerKey = saveBlockerByFeedback[feedbackKey] ?? ''
  return {
    groupProtocolMismatch,
    modelMismatch,
    groupOptions,
    protocolOptions,
    modelOptions,
    feedbackKey,
    saveBlockerKey,
  }
}

export function scopeBlockerAnchor(blocker: MessageId | ''): 'scope' | null {
  switch (blocker) {
    case 'accessKeys.drawer.saveBlockedGroupProtocol':
    case 'accessKeys.drawer.saveBlockedGroupUnavailable':
    case 'accessKeys.drawer.saveBlockedStaleScope':
    case 'accessKeys.drawer.saveBlockedScope':
    case 'accessKeys.drawer.saveBlockedInvalid':
      return 'scope'
    default:
      return null
  }
}
