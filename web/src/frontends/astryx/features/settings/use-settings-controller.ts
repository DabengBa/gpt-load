import { useEffect } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useIntl } from 'react-intl'
import { controlQueryKeys } from '@shared/control/query-keys'
import { settingsQueryOptions, type SettingsPatch } from '@shared/control/resources/settings'
import type { SettingsDraft } from '@shared/domain/settings/settings-patch'
import { formatLocalInstant } from '@shared/lib/format'
import { useT } from '../../app/i18n'
import { useStableLoading } from '../../app/collection-loading'
import { useAppServices } from '../../app/services'
import { useTransientFlag } from '../../app/use-transient-flag'
import { useUnsavedChanges } from '../../app/use-unsaved-changes'
import { useSettingsDraftController } from './use-settings-draft'
import { useSettingsNavigation } from './use-settings-navigation'
import { useSettingsEditorState, useSettingsProxy } from './use-settings-view-state'
import { useSettingsActions } from './use-settings-actions'
import {
  collectChangedSettingKeys,
  collectInvalidSettingsKeys,
  settingLabel,
} from './settings-validation'

function useSavedFeedback(savedAt: Date | null, dirty: boolean) {
  const { value, show, clear } = useTransientFlag(1_600)
  useEffect(() => {
    if (savedAt !== null) show()
  }, [savedAt, show])
  useEffect(() => {
    if (dirty) clear()
  }, [dirty, clear])
  return value
}

function describeSettingsEdits(
  t: ReturnType<typeof useT>,
  patch: SettingsPatch,
  draft: SettingsDraft | null,
  editor: ReturnType<typeof useSettingsEditorState>,
  proxyDirty: boolean,
) {
  const changedKeys = collectChangedSettingKeys(
    patch,
    editor.headerRulesInvalidEdits,
    editor.responseRulesInvalidEdits,
  )
  return {
    changedLabels: [
      ...changedKeys.map((key) => settingLabel(key, t)),
      ...(proxyDirty ? [t('common.proxy.title')] : []),
    ],
    invalidKeys: collectInvalidSettingsKeys(draft, {
      browserAccess: editor.browserAccessValid,
      headerRules: editor.headerRulesValid,
      cors: editor.corsValid,
      responseHeaderRules: editor.responseHeaderRulesValid,
    }),
  }
}

export function useSettingsController() {
  const t = useT()
  const intl = useIntl()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const settingsQuery = useQuery(settingsQueryOptions(apiClient, intl.locale))
  const resource = settingsQuery.data ?? null
  const initialLoading = useStableLoading(
    settingsQuery.isPending && settingsQuery.data === undefined,
  )
  const settingsRefreshing = settingsQuery.data !== undefined && settingsQuery.isFetching
  const controller = useSettingsDraftController({
    client: apiClient,
    resource,
    locale: intl.locale,
  })
  const base = controller.getBase()
  const draft = controller.getDraft()
  const patch = controller.getPatch()

  const pending = controller.isPending()
  const failed = controller.hasFailed()
  const operationLocked = controller.isOperationLocked()
  const savedAt = controller.getSavedAt()
  const proxy = useSettingsProxy(base?.settings.values.proxy_config)
  const editor = useSettingsEditorState(draft)
  const hasLocalEdits =
    editor.headerRulesInvalidEdits || editor.responseRulesInvalidEdits || proxy.proxyState.dirty
  useEffect(() => controller.setLocalEdits(hasLocalEdits), [controller, hasLocalEdits])
  const dirty = controller.isDirty() || hasLocalEdits
  const valid = controller.isValid() && editor.browserAccessValid && !proxy.proxyState.invalid
  const savedFeedback = useSavedFeedback(savedAt, dirty)
  const ready = base !== null && draft !== null
  const navigation = useSettingsNavigation(ready)
  const edits = describeSettingsEdits(t, patch, draft, editor, proxy.proxyState.dirty)
  const savedAtLabel = savedAt ? formatLocalInstant(savedAt.getTime(), intl.locale) : ''
  const saveBarError = failed ? t('settings.saveFailed') : ''
  const unsaved = useUnsavedChanges({
    dirty,
    blocked: operationLocked,
    allowRouteUpdate: (to, from) => to.routeId === from.routeId,
  })
  const actions = useSettingsActions({
    controller,
    proxyState: proxy.proxyState,
    dirty,
    operationLocked,
    resetEditors: editor.resetEditors,
    resetProxy: proxy.resetProxy,
  })
  useEffect(
    () => () => {
      queryClient.removeQueries({ queryKey: controlQueryKeys.settingsAll })
    },
    [queryClient],
  )
  return {
    t,
    settingsQuery,
    resource,
    initialLoading,
    settingsRefreshing,
    controller,
    base,
    draft,
    pending,
    failed,
    operationLocked,
    dirty,
    valid,
    ready,
    savedFeedback,
    savedAtLabel,
    saveBarError,
    ...edits,
    unsaved,
    ...navigation,
    ...proxy,
    ...editor,
    ...actions,
  }
}
