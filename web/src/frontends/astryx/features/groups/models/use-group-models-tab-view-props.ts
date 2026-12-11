import type { ModelDiscoveryDrawerLabels } from '@shared/domain/models/model-draft'

import type { useT } from '../../../app/i18n'
import { scheduleHref } from './group-models-tab-helpers'
import type { GroupModelsTabView } from './GroupModelsTabView'
import type { useGroupModelsTabActions } from './use-group-models-tab-actions'
import type { useGroupModelsTabDiscovery } from './use-group-models-tab-discovery'
import type { useGroupModelsTabEditorState } from './use-group-models-tab-editor-state'

export function useGroupModelsTabViewProps({
  t,
  discoveryDrawerLabels,
  groupId,
  scheduleChannelId,
  unified,
  editor,
  discovery,
  actions,
}: {
  t: ReturnType<typeof useT>
  discoveryDrawerLabels: ModelDiscoveryDrawerLabels
  groupId: number
  scheduleChannelId: string
  unified: boolean
  editor: ReturnType<typeof useGroupModelsTabEditorState>
  discovery: ReturnType<typeof useGroupModelsTabDiscovery>
  actions: ReturnType<typeof useGroupModelsTabActions>
}): React.ComponentProps<typeof GroupModelsTabView> {
  const ctx = { ...editor, ...discovery, ...actions }

  return {
    t,
    groupId,
    scheduleChannelId,
    unified,
    query: ctx.query,
    initialLoading: ctx.initialLoading,
    queryRefreshing: ctx.queryRefreshing,
    supportsModelDiscovery: ctx.supportsModelDiscovery,
    discoveryDrawerLabels,
    routeState: ctx.routeState,
    candidates: ctx.candidates,
    discoveryError: ctx.discoveryError,
    discoveryBaseURLSuggestion: ctx.discoveryBaseURLSuggestion,
    pending: ctx.pending,
    operationBlocked: ctx.operationBlocked,
    recovery: ctx.recovery,
    syncDialogOpen: ctx.syncDialogOpen,
    syncMode: ctx.syncMode,
    syncDiff: ctx.syncDiff,
    syncConflicts: ctx.syncConflicts,
    syncError: ctx.syncError,
    syncDisabled: ctx.syncDisabled,
    syncDisabledReason: ctx.syncDisabledReason,
    emptyConfirmOpen: ctx.emptyConfirmOpen,
    draft: ctx.draft,
    conflicts: ctx.conflicts,
    aliasEditorLabels: ctx.aliasEditorLabels,
    modelEditorRef: ctx.modelEditorRef,
    savedModelIDByKey: ctx.savedModelIDByKey,
    scheduleHrefFor: (item) => scheduleHref(item, groupId),
    probeDialogs: ctx.probeDialogs,
    unsavedChangesDialog: ctx.unsavedChangesDialog,
    dirty: ctx.dirty,
    canSave: ctx.canSave,
    savePending: ctx.savePending,
    saveBarError: ctx.saveBarError,
    savedFeedback: ctx.savedFeedback,
    invalidRowCount: ctx.invalidRowCount,
    currentModelIDs: ctx.currentModelIDs,
    probeProps: {
      nativeProbeProtocols: ctx.nativeProbeProtocols,
      probeProtocolOptions: ctx.probeProtocolOptions,
      probeProtocol: ctx.probeProtocol,
      setProbeProtocol: ctx.setProbeProtocol,
      probePending: ctx.probePending,
      probeRowTarget: ctx.probeRowTarget,
      probeRow: ctx.probeRow,
      supportsModelFingerprint: ctx.supportsModelFingerprint,
      fingerprintRowTarget: ctx.fingerprintRowTarget,
      fingerprintRunning: ctx.fingerprintRunning,
      fingerprintRow: ctx.fingerprintRow,
    },
    onRequestDiscovery: ctx.requestDiscovery,
    onAddManual: ctx.addManual,
    onRefreshRecovery: () => void ctx.refreshAfterUncertainWrite(),
    onQueryRetry: () => void ctx.query.refetch(),
    onCreateManualRow: ctx.createManualRow,
    onUpdateModels: ctx.updateModels,
    onDiscoveryOpenChange: ctx.setDiscoveryOpen,
    onDiscoverySearchChange: ctx.setDiscoverySearch,
    onDiscoveryFilterChange: ctx.setDiscoveryFilter,
    onConfirmCandidates: ctx.confirmCandidates,
    onRequestSync: ctx.requestSync,
    onSyncDialogOpenChange: ctx.setSyncDialogOpenValue,
    onSyncModeChange: ctx.setSyncModeValue,
    onConfirmSync: ctx.confirmSync,
    onEmptyConfirmOpenChange: ctx.onEmptyConfirmOpenChange,
    onEmptyConfirmAction: ctx.onEmptyConfirmAction,
    onDiscard: ctx.discard,
    onRequestSave: ctx.requestSave,
    onFocusFirstInvalid: () => void ctx.modelEditorRef.current?.focusFirstInvalid(),
  }
}
