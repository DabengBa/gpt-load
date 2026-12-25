import { validHeaderRules } from '../../../components/header-rule-rows'
import { collectErrors, createRows, rulesValid } from './parameter-override-rules'
import { useQueryClient } from '@tanstack/react-query'

import type { AccessProtocol, GroupSettingsDto } from '@shared/control/types'
import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import {
  buildGroupSettingsPatch,
  type GroupSettingsDraft,
} from '@shared/domain/groups/settings/group-settings-patch'
import {
  cacheGroupSettings,
  invalidateGroupSettingsDependents,
  updateGroupSettings,
} from '@shared/control/resources/groups'
import { ApiError, RequestCancelledError } from '@shared/http/errors'
import type { useGroupOverrideFlags, useGroupProxyDraft } from './use-group-settings-overrides'

export interface SettingsSaveContext {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  t: ReturnType<typeof useT>
  groupId: number
  active: AbortController
  patch: ReturnType<typeof buildGroupSettingsPatch>
  proxyValue: ReturnType<typeof useGroupProxyDraft>['proxyState']['value']
  isCurrent: () => boolean
  clearController: () => void
  setPending: (pending: boolean) => void
  clearSavedFeedback: () => void
  setError: (message: string) => void
  clearConfirmation: () => void
  requireConfirmation: () => void
  resetSavedDraft: (result: GroupSettingsDto) => void
  cacheResult: (result: GroupSettingsDto) => void
  invalidateDependents: () => Promise<unknown>
  showSavedFeedback: () => void
}
export async function saveGroupSettings(ctx: SettingsSaveContext): Promise<void> {
  const { apiClient, t, groupId, active, patch, proxyValue } = ctx
  ctx.setPending(true)
  ctx.clearSavedFeedback()
  ctx.setError('')
  try {
    const body = {
      ...patch,
      ...(proxyValue !== undefined ? { proxy: proxyValue } : {}),
    }
    const result = await updateGroupSettings(apiClient, groupId, body, active.signal)
    if (!ctx.isCurrent()) return
    ctx.clearConfirmation()
    ctx.resetSavedDraft(result)
    ctx.cacheResult(result)
    await ctx.invalidateDependents()
    ctx.showSavedFeedback()
  } catch (cause: unknown) {
    if (cause instanceof RequestCancelledError || !ctx.isCurrent()) return
    if (cause instanceof ApiError && cause.code === 'SITE_ROOT_CHANGE_CONFIRMATION_REQUIRED') {
      ctx.requireConfirmation()
      ctx.setError(t('siteAccess.confirmError'))
    } else ctx.setError(t('group.settings.saveFailed'))
  } finally {
    if (ctx.isCurrent()) {
      ctx.clearController()
      ctx.setPending(false)
    }
  }
}
export interface EnabledToggleContext {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  queryClient: ReturnType<typeof useQueryClient>
  t: ReturnType<typeof useT>
  groupId: number
  next: boolean
  saveEnabled: (result: GroupSettingsDto) => void
  clearDraftEnabled: () => void
  setEnabledPending: (pending: boolean) => void
  setError: (message: string) => void
}
export async function toggleGroupEnabled(ctx: EnabledToggleContext): Promise<void> {
  const { apiClient, queryClient, t, groupId, next, clearDraftEnabled } = ctx
  ctx.setEnabledPending(true)
  ctx.setError('')
  try {
    const result = await updateGroupSettings(apiClient, groupId, { enabled: next })
    ctx.saveEnabled(result)
    clearDraftEnabled()
    cacheGroupSettings(queryClient, groupId, result)
    await invalidateGroupSettingsDependents(queryClient, groupId)
  } catch {
    ctx.setError(t('group.settings.saveFailed'))
  } finally {
    ctx.setEnabledPending(false)
  }
}
const parameterOverrideOperations = new Set([
  'chat_completion',
  'responses_create',
  'images_generate',
  'embeddings_create',
  'rerank',
])
/**
 * Classic features/groups/settings/GroupSettingsTab.vue — group settings draft
 * editor with runtime overrides, header rules, parameter overrides, and the
 * unified-mode advanced portal into #group-settings-advanced-target.
 */
export function makeAllowRouteUpdate(unified: boolean) {
  return (
    current: { routeId: string; params: Record<string, unknown>; search: Record<string, unknown> },
    next: { routeId: string; params: Record<string, unknown>; search: Record<string, unknown> },
  ) => {
    const sameGroup =
      current.routeId === next.routeId && String(current.params.id) === String(next.params.id)
    if (!sameGroup) return false
    const nextTab = typeof next.search.tab === 'string' ? next.search.tab : undefined
    const currentTab = typeof current.search.tab === 'string' ? current.search.tab : undefined
    if (unified) return nextTab !== 'credentials'
    return nextTab === 'settings' && currentTab === 'settings'
  }
}
export function selectParameterOverrideProtocols(
  selectedChannel:
    { routes: readonly { operation: string; client_protocol: AccessProtocol }[] } | undefined,
): AccessProtocol[] {
  return [
    ...new Set(
      (selectedChannel?.routes ?? [])
        .filter(({ operation }) => parameterOverrideOperations.has(operation))
        .map(({ client_protocol }) => client_protocol),
    ),
  ]
}
export type DraftValidityInput = {
  providerUrlInvalid: boolean
  siteAccessInvalid: boolean
  rootConfirmationRequired: boolean
  nameError: string
  paramErrors: Record<string, string>
  timeoutValid: boolean
  policyCountsValid: boolean
  headerRulesValid: boolean
  parameterOverridesValid: boolean
  proxyInvalid: boolean
}
// Until the first edit, validate the loaded rules without publishing a draft.
export function editorValidity(
  draft: GroupSettingsDraft | undefined,
  headers: ReturnType<typeof useGroupOverrideFlags>['displayedHeaderRules'],
  headerRulesValid: boolean,
  parameterOverridesValid: boolean | undefined,
  t: ReturnType<typeof useT>,
) {
  return {
    headerRulesValid: headerRulesValid && validHeaderRules(headers, 'request'),
    parameterOverridesValid:
      parameterOverridesValid ??
      rulesValid(collectErrors(createRows(draft?.overrides.parameter_overrides ?? []), t)),
  }
}
export function isDraftValid(v: DraftValidityInput): boolean {
  return (
    !v.providerUrlInvalid &&
    !v.siteAccessInvalid &&
    !v.rootConfirmationRequired &&
    !v.nameError &&
    Object.keys(v.paramErrors).length === 0 &&
    v.timeoutValid &&
    v.policyCountsValid &&
    v.headerRulesValid &&
    v.parameterOverridesValid &&
    !v.proxyInvalid
  )
}
export function isDraftDirty(input: {
  deleted: boolean
  patch: object
  headerRulesInvalidEdits: boolean
  parameterOverridesInvalidEdits: boolean
  proxyDirty: boolean
}): boolean {
  return (
    !input.deleted &&
    (Object.keys(input.patch).length > 0 ||
      input.headerRulesInvalidEdits ||
      input.parameterOverridesInvalidEdits ||
      input.proxyDirty)
  )
}
