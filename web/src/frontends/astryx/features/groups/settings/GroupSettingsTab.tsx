import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useState, type ComponentProps, type ReactNode, type Ref } from 'react'
import { createPortal } from 'react-dom'
import type { GroupSettingsDto } from '@shared/control/types'
import type { ChannelFieldDto } from '@shared/control/resources/channels'
import { channelsQueryOptions } from '@shared/control/resources/channels'
import {
  groupModelsQueryOptions,
  groupSettingsQueryOptions,
} from '@shared/control/resources/groups'
import {
  buildGroupSettingsPatch,
  createGroupSettingsDraft,
  type GroupSettingsDraft,
} from '@shared/domain/groups/settings/group-settings-patch'
import { useStableLoading } from '../../../app/collection-loading'
import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { usePortalTarget } from '../../../app/use-portal-target'
import { useTransientFlag } from '../../../app/use-transient-flag'
import type { GroupSettingsEditorHandle, GroupEditorState } from '../editor-handles'
import { GroupSettingsAdvanced } from './GroupSettingsAdvanced'
import { GroupSettingsView } from './GroupSettingsView'
import { useGroupOverrideFlags, useGroupProxyDraft } from './use-group-settings-overrides'
import {
  useGroupSettingsFieldsMutators,
  useGroupSettingsOverrideMutators,
} from './use-group-settings-mutators'
import { useGroupConnectionTest } from './use-group-connection-test'
import { validateGroupSettingsDraft } from './group-settings-validation'
import { useGroupSettingsEditorSync } from './use-group-settings-editor-sync'
import { useGroupSettingsEditorActions } from './use-group-settings-editor-actions'
import {
  editorValidity,
  isDraftDirty,
  isDraftValid,
  selectParameterOverrideProtocols,
} from './group-settings-editor-core'
type AdvancedPanelProps = Parameters<typeof GroupSettingsAdvanced>[0] & {
  portalTarget: HTMLElement | null
  portal: boolean
}
function AdvancedPanel({ portalTarget, portal, ...advancedProps }: AdvancedPanelProps) {
  const advanced = <GroupSettingsAdvanced {...advancedProps} />
  return <>{portal && portalTarget ? createPortal(advanced, portalTarget) : advanced}</>
}
type SettingsViewProps = {
  unified: boolean
  recovery: 'checking' | 'failed' | 'review' | null
  recoverCombined: () => Promise<void>
  refreshing: boolean
  loading: boolean
  failed: boolean
  retry: () => void
  unsavedChangesDialog: ReactNode
  editor: ComponentProps<typeof GroupSettingsView>['editor']
}
function SettingsView({
  unified,
  recovery,
  recoverCombined,
  refreshing,
  loading,
  failed,
  retry,
  unsavedChangesDialog,
  editor,
}: SettingsViewProps) {
  return (
    <GroupSettingsView
      unified={unified}
      recovery={recovery}
      recoverCombined={recoverCombined}
      refreshing={refreshing}
      loading={loading}
      failed={failed}
      retry={retry}
      unsavedChangesDialog={unsavedChangesDialog}
      editor={editor}
    />
  )
}
type GroupSettingsTabProps = {
  groupId: number
  unified?: boolean
  blocked?: boolean
  advancedFooter?: ReactNode
  onStateChange: (state: GroupEditorState) => void
  ref?: Ref<GroupSettingsEditorHandle>
}
function useGroupSettingsEditorModel({
  groupId,
  unified = false,
  blocked = false,
  advancedFooter,
  onStateChange,
  ref,
}: GroupSettingsTabProps) {
  const t = useT()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const query = useQuery(groupSettingsQueryOptions(apiClient, groupId))
  const modelsQuery = useQuery(groupModelsQueryOptions(apiClient, groupId))
  const channelsQuery = useQuery(channelsQueryOptions(apiClient, ''))
  const initialLoading = useStableLoading(query.isPending && query.data === undefined)
  const queryRefreshing = query.data !== undefined && query.isFetching
  const [saved, setSaved] = useState<GroupSettingsDto | undefined>(undefined)
  const [draft, setDraft] = useState<GroupSettingsDraft | undefined>(undefined)
  const [pending, setPending] = useState(false)
  const [enabledPending, setEnabledPending] = useState(false)
  const [deletePending, setDeletePending] = useState(false)
  const [deleted, setDeleted] = useState(false)
  const [error, setError] = useState('')
  const [recovery, setRecovery] = useState<'checking' | 'failed' | 'review' | null>(null)
  const [forceSiteRootConfirmation, setForceSiteRootConfirmation] = useState(false)
  const [connectionPanelOpen, setConnectionPanelOpen] = useState(false)
  const [headerRulesValid, setHeaderRulesValid] = useState(true)
  const [headerRulesInvalidEdits, setHeaderRulesInvalidEdits] = useState(false)
  const [headerRulesEditorRevision, setHeaderRulesEditorRevision] = useState(0)
  const [parameterOverridesValid, setParameterOverridesValid] = useState<boolean>()
  const [parameterOverridesInvalidEdits, setParameterOverridesInvalidEdits] = useState(false)
  const [parameterOverridesEditorRevision, setParameterOverridesEditorRevision] = useState(0)
  const {
    value: savedFeedback,
    clear: clearSavedFeedback,
    show: showSavedFeedback,
  } = useTransientFlag(1_600)
  const headerActionsTarget = usePortalTarget('group-header-actions')
  const advancedTarget = usePortalTarget('group-settings-advanced-target')
  const selectedChannel = channelsQuery.data?.items.find(
    ({ channel_id }) => channel_id === draft?.channel_id,
  )
  const channelParamFields: ChannelFieldDto[] = selectedChannel?.param_fields ?? []
  const channelParamsDisabled = selectedChannel === undefined
  const proxySupported = selectedChannel?.capabilities.outbound_proxy ?? false
  const parameterOverrideProtocols = selectParameterOverrideProtocols(selectedChannel)
  const proxyDraft = useGroupProxyDraft({ saved, proxySupported, t })
  const {
    proxyMode,
    proxyEndpoint,
    setProxyEndpoint,
    proxyState,
    proxyOverridden,
    proxyPendingRestore,
    proxyValue,
    toggleProxyOverride,
  } = proxyDraft
  const resetProxyDraft: typeof proxyDraft.resetProxyDraft = (mode) =>
    proxyDraft.resetProxyDraft(mode)
  const patch =
    saved && draft ? buildGroupSettingsPatch(saved, draft, forceSiteRootConfirmation) : {}
  const dirty = isDraftDirty({
    deleted,
    patch,
    headerRulesInvalidEdits,
    parameterOverridesInvalidEdits,
    proxyDirty: proxyState.dirty,
  })
  const mutationPending = pending || deletePending || blocked
  const {
    nameError,
    paramErrors,
    timeoutValid,
    policyCountsValid,
    rootConfirmationRequired,
    siteAccessInvalid,
    connectionSiteAccessMissing,
    providerUrlInvalid,
  } = validateGroupSettingsDraft(saved, draft, channelParamFields, forceSiteRootConfirmation, t)
  const {
    form: connectionTestForm,
    closeTemporaryKey,
    invalidateBaseURLTest,
    resetResult: resetConnectionTestResult,
  } = useGroupConnectionTest({
    apiClient,
    t,
    groupId,
    saved,
    draft,
    selectedChannel,
    proxyState,
    proxyPendingRestore,
    proxySupported,
    mutationPending,
  })
  const {
    isPendingRestore,
    headerRulesOverridden,
    headerRulesPendingRestore,
    displayedHeaderRules,
    affinity,
    websocket,
    reasoningStatusFilter,
  } = useGroupOverrideFlags(saved, draft, t)
  const valid = isDraftValid({
    providerUrlInvalid,
    siteAccessInvalid,
    rootConfirmationRequired,
    nameError,
    paramErrors,
    timeoutValid,
    policyCountsValid,
    ...editorValidity(draft, displayedHeaderRules, headerRulesValid, parameterOverridesValid, t),
    proxyInvalid: proxyState.invalid,
  })
  const {
    updateParam,
    selectChannel,
    setTimeoutOverride,
    setTimeoutValue,
    setPolicyCountOverride,
    setPolicyCountValue,
    policyCountError,
  } = useGroupSettingsFieldsMutators({
    saved,
    draft,
    setDraft,
    isMutationPending: () => stateRef.current.mutationPending,
    t,
  })
  const {
    updateHeaderRules,
    toggleHeaderRulesOverride,
    updateParameterOverrides,
    toggleAffinityOverride,
    setAffinityValue,
    toggleWebsocketOverride,
    setWebsocketValue,
    toggleReasoningStatusFilterOverride,
    setReasoningStatusFilterValue,
  } = useGroupSettingsOverrideMutators({
    saved,
    setDraft,
    overridden: {
      headerRules: headerRulesOverridden,
      affinity: affinity.overridden,
      websocket: websocket.overridden,
      reasoningStatusFilter: reasoningStatusFilter.overridden,
    },
    onHeaderRulesReset: () => {
      setHeaderRulesValid(true)
      setHeaderRulesInvalidEdits(false)
      setHeaderRulesEditorRevision((rev) => rev + 1)
    },
  })
  function resetSavedDraft(settings: GroupSettingsDto): void {
    setSaved(settings)
    setDraft(createGroupSettingsDraft(settings))
    resetConnectionTestResult()
    setHeaderRulesValid(true)
    setHeaderRulesInvalidEdits(false)
    setHeaderRulesEditorRevision((rev) => rev + 1)
    setParameterOverridesValid(undefined)
    setParameterOverridesInvalidEdits(false)
    setParameterOverridesEditorRevision((rev) => rev + 1)
    resetProxyDraft(settings.proxy.configured_mode)
  }
  const { unsavedChangesDialog, consumeCurrentQuery, stateRef } = useGroupSettingsEditorSync({
    saved,
    queryData: query.data,
    dirty,
    mutationPending,
    deleted,
    blocked,
    unified,
    resetSavedDraft,
    clearSavedFeedback,
  })
  const {
    requestSave,
    discard,
    recoverCombined,
    onDeleted,
    setGroupEnabled,
    headerSummary,
    applyBaseURLSuggestion,
  } = useGroupSettingsEditorActions({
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
  })
  function baseFormProps(saved: GroupSettingsDto, draft: GroupSettingsDraft) {
    return {
      channelId: draft.channel_id,
      channels: channelsQuery.data?.items ?? [],
      selectedChannel: selectedChannel ?? null,
      channelsLoading: channelsQuery.isFetching,
      channelsError: channelsQuery.isError,
      paramFields: channelParamFields,
      params: draft.params,
      name: draft.name,
      ...connectionTestForm,
      savedCredentialUnavailable: saved.channel_id !== draft.channel_id,
      onApplyBaseURLSuggestion: applyBaseURLSuggestion,
      enabled: saved.enabled,
      pending: mutationPending,
      paramsDisabled: channelParamsDisabled,
      nameError,
      paramErrors,
      onParamChange: updateParam,
      onChannelSelect: selectChannel,
      onChannelsRetry: () => void channelsQuery.refetch(),
      onNameChange: (value: string) =>
        setDraft((current) => (current ? { ...current, name: value } : current)),
      onSetEnabled: (value: boolean) => void setGroupEnabled(value),
    }
  }
  function onConnectionPanelChange(open: boolean) {
    closeTemporaryKey()
    setConnectionPanelOpen(open)
  }
  const editor =
    saved && draft
      ? {
          unified,
          error,
          siteAccessInvalid,
          connectionSiteAccessMissing,
          rootConfirmationRequired,
          channelParamsDisabled,
          connectionPanelOpen,
          onConnectionPanelChange,
          form: baseFormProps(saved, draft),
          enabledPending,
          headerActionsTarget,
          advanced: (
            <AdvancedPanel
              standalone={unified}
              footer={advancedFooter}
              saved={saved}
              draft={draft}
              pending={mutationPending}
              proxy={{
                mode: proxyMode,
                endpoint: proxyEndpoint,
                supported: proxySupported,
                overridden: proxyOverridden,
                pendingRestore: proxyPendingRestore,
                value: proxyValue,
                disabled: mutationPending || selectedChannel === undefined || !proxySupported,
              }}
              onProxyModeChange={resetProxyDraft}
              onProxyEndpointChange={setProxyEndpoint}
              onToggleProxy={toggleProxyOverride}
              websocket={{
                overridden: websocket.overridden,
                pendingRestore: websocket.pendingRestore,
                label: websocket.label,
              }}
              onToggleWebsocket={toggleWebsocketOverride}
              onSetWebsocket={setWebsocketValue}
              reasoningStatusFilter={{
                overridden: reasoningStatusFilter.overridden,
                label: reasoningStatusFilter.label,
              }}
              onToggleReasoningStatusFilter={toggleReasoningStatusFilterOverride}
              onSetReasoningStatusFilter={setReasoningStatusFilterValue}
              affinity={{
                overridden: affinity.overridden,
                pendingRestore: affinity.pendingRestore,
                label: affinity.label,
              }}
              onToggleAffinity={toggleAffinityOverride}
              onSetAffinity={setAffinityValue}
              isPendingRestore={isPendingRestore}
              onSetTimeoutOverride={setTimeoutOverride}
              onSetTimeoutValue={setTimeoutValue}
              onSetPolicyCountOverride={setPolicyCountOverride}
              onSetPolicyCountValue={setPolicyCountValue}
              onPolicyCountError={policyCountError}
              parameterOverrides={{
                revision: parameterOverridesEditorRevision,
                protocols: parameterOverrideProtocols,
                models: modelsQuery.data?.items ?? [],
                onValidChange: setParameterOverridesValid,
                onInvalidEditsChange: setParameterOverridesInvalidEdits,
                onChange: updateParameterOverrides,
              }}
              headerRules={{
                overridden: headerRulesOverridden,
                pendingRestore: headerRulesPendingRestore,
                revision: headerRulesEditorRevision,
                value: displayedHeaderRules,
                summary: headerSummary(),
                onToggle: toggleHeaderRulesOverride,
                onValidChange: setHeaderRulesValid,
                onInvalidEditsChange: setHeaderRulesInvalidEdits,
                onChange: updateHeaderRules,
              }}
              portal={unified}
              portalTarget={advancedTarget}
            />
          ),
          siteAccess: {
            groupId,
            providerUrlInvalid,
            saved,
            draft,
            access: query.data?.site_access ?? saved.site_access,
            forceConfirmation: forceSiteRootConfirmation,
            disabled: mutationPending,
            onChange: (value: Partial<GroupSettingsDraft>) =>
              setDraft((current) => (current ? { ...current, ...value } : current)),
          },
          saveBar: {
            groupId,
            groupName: saved.name,
            dirty,
            pending,
            blocked: mutationPending,
            error,
            savedFeedback,
            valid,
            deletePending,
            deleted,
            onDeletePendingChange: setDeletePending,
            onDeleted,
            onDiscard: discard,
            onSave: requestSave,
          },
        }
      : null
  return {
    unified,
    recovery,
    recoverCombined,
    queryRefreshing,
    initialLoading,
    query,
    unsavedChangesDialog,
    editor,
  }
}
export function GroupSettingsTab(props: GroupSettingsTabProps) {
  const model = useGroupSettingsEditorModel(props)
  return (
    <SettingsView
      unified={model.unified}
      recovery={model.recovery}
      recoverCombined={model.recoverCombined}
      refreshing={model.queryRefreshing}
      loading={(model.query.isPending && !model.query.data) || model.initialLoading}
      failed={model.query.isError && !model.query.data}
      retry={() => void model.query.refetch()}
      unsavedChangesDialog={model.unsavedChangesDialog}
      editor={model.editor}
    />
  )
}
