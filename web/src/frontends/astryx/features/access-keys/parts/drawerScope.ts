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
  const scopeValid = validateAccessKeyScope({
    base: baseFilters,
    filters: draftFilters,
    modes: draftScopeModes,
    groupCatalog: { state: groupCatalogState, ids: groups.map(({ id }) => id) },
  })
  let feedbackKey: MessageId | '' = ''
  if (groupProtocolMismatch) feedbackKey = 'accessKeys.drawer.groupProtocolMismatch'
  else if (!scopeValid) {
    const effective = materializeAccessKeyFilters(draftFilters, draftScopeModes)
    if (
      (['groups', 'protocols', 'models'] as const).some(
        (dimension) =>
          draftScopeModes[dimension] === 'restricted' && effective[dimension].length === 0,
      )
    ) {
      feedbackKey = 'accessKeys.drawer.scopeIncomplete'
    } else if (groupCatalogState === 'loading' || groupCatalogState === 'error') {
      feedbackKey = 'accessKeys.drawer.groupScopeUnavailable'
    } else if (groupCatalogState === 'stale') {
      feedbackKey = 'accessKeys.drawer.staleGroupScopeInvalid'
    } else {
      feedbackKey = 'accessKeys.drawer.scopeIncomplete'
    }
  }
  let saveBlockerKey: MessageId | '' = ''
  switch (feedbackKey) {
    case 'accessKeys.drawer.groupProtocolMismatch':
      saveBlockerKey = 'accessKeys.drawer.saveBlockedGroupProtocol'
      break
    case 'accessKeys.drawer.groupScopeUnavailable':
      saveBlockerKey = 'accessKeys.drawer.saveBlockedGroupUnavailable'
      break
    case 'accessKeys.drawer.staleGroupScopeInvalid':
      saveBlockerKey = 'accessKeys.drawer.saveBlockedStaleScope'
      break
    case 'accessKeys.drawer.scopeIncomplete':
      saveBlockerKey = 'accessKeys.drawer.saveBlockedScope'
      break
    default:
      break
  }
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
