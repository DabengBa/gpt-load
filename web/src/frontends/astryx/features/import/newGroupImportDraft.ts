import type { ChannelDto } from '@shared/control/resources/channels'
import {
  isSameTargetConflictData,
  type GroupCreateRequest,
  type SameTargetConflictData,
} from '@shared/control/resources/groups'
import { proxyMutation } from '@shared/control/resources/proxy'

import { mapConnectionToChannel, parseConnectionJSON } from '@shared/domain/import/connection-json'
import { toGroupModels, type ImportDraft } from '@shared/domain/import/model-draft'
import { ApiError } from '@shared/http/errors'

export function freshDraft(): ImportDraft {
  return {
    mode: 'new',
    channel_id: '',
    params: {},
    proxy: { mode: 'inherit', url: '' },
    name: '',
    provider_url: '',
    site_user_id: '',
    credentials: '',
    models: [],
  }
}

export function cloneDraft(source: ImportDraft): ImportDraft {
  return {
    ...source,
    params: { ...source.params },
    proxy: { ...source.proxy },
    models: source.models.map((model) => ({ ...model, sources: [...model.sources] })),
  }
}

export function sameTargetConflict(cause: unknown): SameTargetConflictData | null {
  return cause instanceof ApiError &&
    cause.code === 'CHANNEL_TARGET_CONFLICT' &&
    isSameTargetConflictData(cause.data)
    ? cause.data
    : null
}

export function initialChannelParams(channel: ChannelDto): Record<string, string> {
  return Object.fromEntries(
    channel.param_fields
      .filter(({ required, default_value: defaultValue }) => required || defaultValue !== null)
      .map(({ key, default_value: defaultValue }) => [key, defaultValue ?? '']),
  )
}

export function connectionMappingBlockedFor(
  draft: ImportDraft,
  channel: ChannelDto | null,
  connectionUnsupported: boolean,
): boolean {
  const parsed = parseConnectionJSON(draft.credentials)
  if (!parsed) return connectionUnsupported
  if (!channel) return true
  const mapping = mapConnectionToChannel(parsed, channel)
  return (
    mapping.credentials === null ||
    mapping.urlParamKey === null ||
    draft.credentials !== mapping.credentials
  )
}

export function buildCreateBody(
  draft: ImportDraft,
  siteAccessToken: string,
  proxyOverride: GroupCreateRequest['proxy'],
  confirmSameTarget: boolean,
): GroupCreateRequest {
  const name = draft.name.trim()
  return {
    channel_id: draft.channel_id,
    params: Object.fromEntries(
      Object.entries(draft.params).map(([key, value]) => [key, value.trim()]),
    ),
    ...(proxyOverride === undefined ? {} : { proxy: proxyOverride }),
    ...(name ? { name } : {}),
    provider_url: draft.provider_url.trim() || null,
    ...(draft.site_user_id.trim() && siteAccessToken.trim()
      ? { site_access: { user_id: draft.site_user_id.trim(), access_token: siteAccessToken } }
      : {}),
    models: toGroupModels(draft.models),
    credential: draft.credentials,
    confirm_same_target: confirmSameTarget,
  }
}

export function draftProxyFor(
  draft: ImportDraft,
  channel: ChannelDto | null,
): {
  override: GroupCreateRequest['proxy']
  error: string
} {
  const mutation = proxyMutation(draft.proxy.mode, draft.proxy.url)
  if (channel?.capabilities.outbound_proxy !== true) return { override: undefined, error: '' }
  return {
    override: mutation === undefined || mutation === null ? undefined : mutation,
    error: mutation === undefined ? 'common.proxy.invalid' : '',
  }
}
