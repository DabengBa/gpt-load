import type { GroupSettingsDto } from '@shared/control/types'
import type { ChannelFieldDto } from '@shared/control/resources/channels'
import { isValidUpstreamBaseURL } from '@shared/lib/upstream-base-url'
import {
  groupTimeoutKeys as timeoutKeys,
  groupPolicyCountKeys as policyCountKeys,
  requiresSiteRootConfirmation,
  extractSiteRootUrl,
  isValidProviderUrlForWrite,
  type GroupSettingsDraft,
} from '@shared/domain/groups/settings/group-settings-patch'
import type { useT } from '../../../app/i18n'

export function validateGroupSettingsDraft(
  saved: GroupSettingsDto | undefined,
  draft: GroupSettingsDraft | undefined,
  channelParamFields: ChannelFieldDto[],
  forceSiteRootConfirmation: boolean,
  t: ReturnType<typeof useT>,
) {
  const nameError = draft?.name.trim() ? '' : t('group.settings.base.nameError')
  const paramErrors: Record<string, string> = {}
  for (const field of channelParamFields) {
    const value = draft?.params[field.key]?.trim() ?? ''
    if (field.required && !value) {
      paramErrors[field.key] = t('group.settings.base.paramRequired', { field: field.label })
    } else if (field.input_kind === 'url' && value && !isValidUpstreamBaseURL(value)) {
      paramErrors[field.key] = t('group.settings.base.upstreamUrlError')
    }
  }
  const timeoutValid = timeoutKeys.every((key) => {
    const value = draft?.overrides[key]
    return (
      value === undefined ||
      (Number.isSafeInteger(value) &&
        (key === 'stream_total_timeout' ? value >= 0 && value <= 9_223_372_036 : value > 0))
    )
  })
  const policyCountsValid = policyCountKeys.every((key) => {
    const value = draft?.overrides[key]
    return value === undefined || (Number.isSafeInteger(value) && value >= 0)
  })
  const rootConfirmationRequired =
    !!saved &&
    !!draft &&
    (forceSiteRootConfirmation || requiresSiteRootConfirmation(saved, draft)) &&
    !draft.clearSiteAccessToken &&
    !draft.siteAccessToken.trim() &&
    !draft.confirmSiteRootChange
  const siteAccessInvalid =
    !!saved &&
    !!draft &&
    ((saved.site_access.token_configured && !draft.clearSiteAccessToken) ||
      !!draft.siteAccessToken.trim()) &&
    (!draft.siteUserId.trim() || !extractSiteRootUrl(draft.provider_url ?? ''))
  const siteAccessMissingLabels =
    draft === undefined
      ? []
      : [
          ...(!draft.siteUserId.trim() ? [t('siteAccess.userId')] : []),
          ...(!extractSiteRootUrl(draft.provider_url ?? '') ? [t('siteAccess.missingRoot')] : []),
        ]
  const connectionSiteAccessMissing =
    siteAccessMissingLabels.length === 2 ? t('siteAccess.required') : siteAccessMissingLabels[0]
  const providerUrlInvalid =
    !!draft?.provider_url?.trim() &&
    (draft.provider_url !== saved?.provider_url ||
      (!draft.clearSiteAccessToken &&
        (!!draft.siteAccessToken.trim() ||
          (saved?.site_access.token_configured &&
            draft.siteUserId.trim() !== saved.site_access.user_id)))) &&
    !isValidProviderUrlForWrite(draft.provider_url)
  return {
    nameError,
    paramErrors,
    timeoutValid,
    policyCountsValid,
    rootConfirmationRequired,
    siteAccessInvalid,
    connectionSiteAccessMissing,
    providerUrlInvalid,
  }
}
