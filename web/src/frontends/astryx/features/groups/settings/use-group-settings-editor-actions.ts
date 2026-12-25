import {
  useEffect,
  useImperativeHandle,
  useRef,
  type Dispatch,
  type Ref,
  type SetStateAction,
} from 'react'
import { useQueryClient } from '@tanstack/react-query'
import type { GroupSettingsDto } from '@shared/control/types'
import {
  cacheGroupSettings,
  cacheRecoveredGroupSettings,
  getGroupSettings,
  invalidateGroupSettingsDependents,
} from '@shared/control/resources/groups'
import { ApiError } from '@shared/http/errors'
import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import type { GroupEditorState, GroupSettingsEditorHandle } from '../editor-handles'
import {
  buildGroupSettingsPatch,
  type GroupSettingsDraft,
} from '@shared/domain/groups/settings/group-settings-patch'
import { useGroupOverrideFlags, useGroupProxyDraft } from './use-group-settings-overrides'
import { useGroupSettingsFieldsMutators } from './use-group-settings-mutators'
import { useGroupSettingsEditorReport } from './use-group-settings-editor-report'
import type { useGroupSettingsEditorSync } from './use-group-settings-editor-sync'
import { saveGroupSettings, toggleGroupEnabled } from './group-settings-editor-core'
export type GroupSettingsEditorActionsInput = {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  queryClient: ReturnType<typeof useQueryClient>
  t: ReturnType<typeof useT>
  groupId: number
  onStateChange: (state: GroupEditorState) => void
  ref?: Ref<GroupSettingsEditorHandle>
  saved: GroupSettingsDto | undefined
  draft: GroupSettingsDraft | undefined
  setSaved: Dispatch<SetStateAction<GroupSettingsDto | undefined>>
  setDraft: Dispatch<SetStateAction<GroupSettingsDraft | undefined>>
  setPending: Dispatch<SetStateAction<boolean>>
  setEnabledPending: Dispatch<SetStateAction<boolean>>
  setDeleted: Dispatch<SetStateAction<boolean>>
  error: string
  savedFeedback: boolean
  setError: (message: string) => void
  setRecovery: (recovery: 'checking' | 'failed' | 'review' | null) => void
  setForceSiteRootConfirmation: (value: boolean) => void
  clearSavedFeedback: () => void
  showSavedFeedback: () => void
  patch: ReturnType<typeof buildGroupSettingsPatch>
  proxyState: ReturnType<typeof useGroupProxyDraft>['proxyState']
  mutationPending: boolean
  valid: boolean
  dirty: boolean
  recovery: 'checking' | 'failed' | 'review' | null
  enabledPending: boolean
  channelParamsDisabled: boolean
  displayedHeaderRules: ReturnType<typeof useGroupOverrideFlags>['displayedHeaderRules']
  stateRef: ReturnType<typeof useGroupSettingsEditorSync>['stateRef']
  consumeCurrentQuery: () => void
  resetSavedDraft: (settings: GroupSettingsDto) => void
  invalidateBaseURLTest: () => void
  updateParam: ReturnType<typeof useGroupSettingsFieldsMutators>['updateParam']
}
export function useGroupSettingsEditorActions({
  apiClient,
  queryClient,
  t,
  groupId,
  onStateChange,
  ref,
  saved,
  draft,
  setSaved,
  setDraft,
  setPending,
  setEnabledPending,
  setDeleted,
  error,
  savedFeedback,
  setError,
  setRecovery,
  setForceSiteRootConfirmation,
  clearSavedFeedback,
  showSavedFeedback,
  patch,
  proxyState,
  mutationPending,
  valid,
  dirty,
  recovery,
  enabledPending,
  channelParamsDisabled,
  displayedHeaderRules,
  stateRef,
  consumeCurrentQuery,
  resetSavedDraft,
  invalidateBaseURLTest,
  updateParam,
}: GroupSettingsEditorActionsInput) {
  const controllerRef = useRef<AbortController | undefined>(undefined)
  function requestSave(): void {
    if (!dirty || !valid || stateRef.current.mutationPending || recovery !== null) return
    void save()
  }
  async function save(): Promise<void> {
    if (!saved || !draft || stateRef.current.mutationPending || !valid) return
    const active = new AbortController()
    controllerRef.current = active
    await saveGroupSettings({
      apiClient,
      t,
      groupId,
      active,
      patch,
      proxyValue: proxyState.dirty ? proxyState.value : undefined,
      isCurrent: () => controllerRef.current === active,
      clearController: () => {
        controllerRef.current = undefined
      },
      setPending,
      clearSavedFeedback,
      setError,
      clearConfirmation: () => setForceSiteRootConfirmation(false),
      requireConfirmation: () => {
        setForceSiteRootConfirmation(true)
        setDraft((current) => (current ? { ...current, confirmSiteRootChange: false } : current))
      },
      resetSavedDraft,
      cacheResult: (result) => cacheGroupSettings(queryClient, groupId, result),
      invalidateDependents: () => invalidateGroupSettingsDependents(queryClient, groupId),
      showSavedFeedback,
    })
  }
  function discard(): void {
    if (!saved || stateRef.current.mutationPending || (recovery !== null && recovery !== 'review'))
      return
    setError('')
    setForceSiteRootConfirmation(false)
    clearSavedFeedback()
    setRecovery(null)
    resetSavedDraft(saved)
    consumeCurrentQuery()
  }
  // 分组总闸不再走表单草稿：它是立即生效的动作，语义与调度页条目开关一致。
  // 成功后只同步 enabled 字段，保留用户在表单里尚未保存的其它改动。
  async function setGroupEnabled(next: boolean): Promise<void> {
    const base = saved
    if (!base || enabledPending || next === base.enabled) return
    await toggleGroupEnabled({
      apiClient,
      queryClient,
      t,
      groupId,
      next,
      saveEnabled: setSaved,
      clearDraftEnabled: () =>
        setDraft((current) => (current ? { ...current, enabled: next } : current)),
      setEnabledPending,
      setError,
    })
  }
  function onDeleted(): void {
    setDeleted(true)
    setError('')
  }
  async function recoverCombined(): Promise<void> {
    setRecovery('checking')
    try {
      const result = await getGroupSettings(apiClient, groupId)
      await cacheRecoveredGroupSettings(queryClient, groupId, result)
      // Update the discard baseline, but retain the draft until the user reviews it.
      setSaved(result)
      setRecovery('review')
    } catch {
      setRecovery('failed')
    }
  }
  function headerSummary(): string {
    return t('group.settings.runtime.headerSummary', {
      set: Object.keys(displayedHeaderRules.set).length,
      default: Object.keys(displayedHeaderRules.default).length,
      remove: displayedHeaderRules.remove.length,
    })
  }
  function applyBaseURLSuggestion(baseURL: string): void {
    if (mutationPending || channelParamsDisabled || !draft) return
    invalidateBaseURLTest()
    updateParam('base_url', baseURL)
  }
  useImperativeHandle(ref, () => ({
    requestSave,
    discard,
    recoverCombined,
    prepareCombined: () =>
      !saved || !draft || !valid || stateRef.current.mutationPending || recovery !== null
        ? undefined
        : {
            ...patch,
            ...(proxyState.dirty && proxyState.value !== undefined
              ? { proxy: proxyState.value }
              : {}),
          },
    acceptCombined: async (result) => {
      setForceSiteRootConfirmation(false)
      setError('')
      await cacheRecoveredGroupSettings(queryClient, groupId, result)
      resetSavedDraft(result)
      await invalidateGroupSettingsDependents(queryClient, groupId)
      showSavedFeedback()
    },
    failCombined: (cause) => {
      if (cause instanceof ApiError && cause.code === 'SITE_ROOT_CHANGE_CONFIRMATION_REQUIRED') {
        setForceSiteRootConfirmation(true)
        setDraft((current) => (current ? { ...current, confirmSiteRootChange: false } : current))
        setError(t('siteAccess.confirmError'))
      } else setError(t('group.settings.saveFailed'))
    },
  }))
  useGroupSettingsEditorReport(onStateChange, {
    dirty,
    reviewing: recovery === 'review',
    pending: mutationPending,
    error,
    saved: savedFeedback,
    valid,
    invalidRecovery: recovery !== null,
    channelId: draft?.channel_id,
  })
  useEffect(
    () => () => {
      controllerRef.current?.abort()
    },
    [],
  )
  return {
    requestSave,
    discard,
    recoverCombined,
    onDeleted,
    setGroupEnabled,
    headerSummary,
    applyBaseURLSuggestion,
  }
}
