import { AlertDialog, Button, EmptyState, Skeleton, Tooltip, Icon, Heading, VStack, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import type { UseQueryResult } from '@tanstack/react-query'
import { Plus, RefreshCw, TriangleAlert } from 'lucide-react'
import type { ComponentProps, ReactNode, Ref } from 'react'

import type {
  GroupModelsDto,
  ModelDiscoveryBaseURLSuggestion,
} from '@shared/control/resources/groups'
import type { ModelCandidate } from '@shared/control/resources/providers'
import type {
  ModelAliasEditorLabels,
  ModelDiscoveryDrawerLabels,
} from '@shared/domain/models/model-draft'
import type { ModelDraftItem, ModelNameConflict } from '@shared/domain/groups/models/model-diff'
import type { GroupModelsRouteState } from '@shared/routing/group-detail-route'

import { StickySaveBar } from '../../../components/StickySaveBar'
import { InlineNotice } from '../../../components/InlineNotice'
import { ModelDiscoveryDrawer } from '../../models/ModelDiscoveryDrawer'
import type { ModelAliasEditorHandle } from '../../models/ModelAliasEditor'
import { GroupModelSyncDialog } from './GroupModelSyncDialog'
import { GroupModelTable } from './GroupModelTable'
import { styles } from './group-models-tab.styles'
import { useT } from '../../../app/i18n'

export interface GroupModelsTabViewProps {
  t: ReturnType<typeof useT>
  groupId: number
  scheduleChannelId: string

  unified: boolean
  query: UseQueryResult<GroupModelsDto>
  initialLoading: boolean
  queryRefreshing: boolean
  supportsModelDiscovery: boolean
  discoveryDrawerLabels: ModelDiscoveryDrawerLabels
  routeState: GroupModelsRouteState

  candidates: ModelCandidate[]
  discoveryError: string
  discoveryBaseURLSuggestion: ModelDiscoveryBaseURLSuggestion | undefined

  pending: 'discover' | 'save' | 'sync' | null
  operationBlocked: boolean

  recovery: 'checking' | 'ready' | 'failed' | 'conflict' | null
  syncDialogOpen: boolean
  syncMode: 'full' | 'add' | 'cleanup'
  syncDiff: Pick<ComponentProps<typeof GroupModelSyncDialog>, 'additions' | 'removals'>
  syncConflicts: ComponentProps<typeof GroupModelSyncDialog>['conflicts']
  syncError: string
  syncDisabled: boolean
  syncDisabledReason: string | undefined
  emptyConfirmOpen: boolean

  draft: ModelDraftItem[]
  conflicts: ModelNameConflict[]
  aliasEditorLabels: ModelAliasEditorLabels
  modelEditorRef: Ref<ModelAliasEditorHandle>
  savedModelIDByKey: Map<number, string>
  scheduleHrefFor: (item: ModelDraftItem) => string
  probeDialogs: ReactNode
  unsavedChangesDialog: ReactNode
  dirty: boolean
  canSave: boolean
  savePending: boolean
  saveBarError: string
  savedFeedback: boolean
  invalidRowCount: number
  currentModelIDs: string[]
  probeProps: Pick<
    ComponentProps<typeof GroupModelTable>,
    | 'nativeProbeProtocols'
    | 'probeProtocolOptions'
    | 'probeProtocol'
    | 'setProbeProtocol'
    | 'probePending'
    | 'probeRowTarget'
    | 'probeRow'
    | 'supportsModelFingerprint'
    | 'fingerprintRowTarget'
    | 'fingerprintRunning'
    | 'fingerprintRow'
  >
  onRequestDiscovery: () => void
  onAddManual: () => void
  onRefreshRecovery: () => void
  onQueryRetry: () => void
  onCreateManualRow: () => ModelDraftItem
  onUpdateModels: (models: ModelDraftItem[]) => void
  onDiscoveryOpenChange: (open: boolean) => void
  onDiscoverySearchChange: (value: string) => void
  onDiscoveryFilterChange: (value: 'unadded' | 'all') => void
  onConfirmCandidates: (candidates: ModelCandidate[]) => void
  onRequestSync: () => void
  onSyncDialogOpenChange: (open: boolean) => void
  onSyncModeChange: (mode: 'full' | 'add' | 'cleanup') => void
  onConfirmSync: () => void
  onEmptyConfirmOpenChange: (open: boolean) => void
  onEmptyConfirmAction: () => void
  onDiscard: () => void
  onRequestSave: () => void
  onFocusFirstInvalid: () => void
}

function ModelsHeader(props: GroupModelsTabViewProps) {
  const { t, query, pending, operationBlocked, supportsModelDiscovery } = props
  return (
    <VStack as="header" xstyle={styles.header}>
      <Heading level={2} id="group-models-heading" xstyle={styles.heading}>
        {t('group.modelEditor.title')}
      </Heading>
      <Text as="div" type="inherit" display="block" xstyle={styles.headerActions}>
        {supportsModelDiscovery && (
          <Button
            variant="secondary"
            size="sm"
            isLoading={pending === 'discover'}
            isDisabled={!query.data || operationBlocked}
            onClick={props.onRequestDiscovery}
            icon={<Icon icon={RefreshCw} size="sm" />}
            label={t('group.modelEditor.discover')}
          />
        )}
        <Button
          size="sm"
          isDisabled={!query.data || operationBlocked}
          onClick={props.onAddManual}
          icon={<Icon icon={Plus} size="sm" />}
          label={t('group.modelEditor.add')}
        />
      </Text>
    </VStack>
  )
}

function RecoveryAlert({
  recovery,
  t,
  onRetry,
  onReview,
}: {
  recovery: GroupModelsTabViewProps['recovery']
  t: ReturnType<typeof useT>
  onRetry: () => void
  onReview: () => void
}) {
  return (
    <Text as="div" type="inherit" display="block" role="alert">
      {t(
        recovery === 'failed'
          ? 'group.modelEditor.recoveryFailed'
          : recovery === 'conflict'
            ? 'group.modelEditor.recoveryConflict'
            : recovery === 'checking'
              ? 'group.modelEditor.recoveryChecking'
              : 'group.modelEditor.recoveryReady',
      )}
      {recovery === 'failed' && <Button size="sm" label={t('common.retry')} onClick={onRetry} />}
      {(recovery === 'ready' || recovery === 'conflict') && (
        <Button size="sm" label={t('group.modelEditor.reviewServer')} onClick={onReview} />
      )}
    </Text>
  )
}

function ModelStatusText({
  savePending,
  savedFeedback,
  dirty,
  t,
}: {
  savePending: boolean
  savedFeedback: boolean
  dirty: boolean
  invalidRowCount: number
  t: ReturnType<typeof useT>
}) {
  if (savePending) return <strong>{t('group.modelEditor.saving')}</strong>
  if (savedFeedback) return <strong>{t('group.modelEditor.savedFeedback')}</strong>
  if (dirty) return <strong>{t('group.modelEditor.unsaved')}</strong>
  return <strong>{t('group.modelEditor.saved')}</strong>
}

function ModelStatusNote({
  savePending,
  savedFeedback,
  dirty,
  invalidRowCount,
  t,
}: {
  savePending: boolean
  savedFeedback: boolean
  dirty: boolean
  invalidRowCount: number
  t: ReturnType<typeof useT>
}) {
  if (savePending) return <Text as="span" type="inherit">{t('group.modelEditor.savingNote')}</Text>
  if (savedFeedback) return <Text as="span" type="inherit">{t('group.modelEditor.savedFeedbackNote')}</Text>
  if (dirty && invalidRowCount > 0)
    return <Text as="span" type="inherit">{t('group.modelEditor.invalidNote', { count: invalidRowCount })}</Text>
  if (dirty) return <Text as="span" type="inherit">{t('group.modelEditor.dirtyNote')}</Text>
  return <Text as="span" type="inherit">{t('group.modelEditor.saveNote')}</Text>
}

export function GroupModelsTabView(props: GroupModelsTabViewProps) {
  const { t, query, initialLoading, queryRefreshing, recovery, unsavedChangesDialog } = props
  return (
    <section {...stylex.props(styles.root)} aria-labelledby="group-models-heading">
      <ModelsHeader {...props} />
      {recovery !== null && (
        <RecoveryAlert
          recovery={recovery}
          t={t}
          onRetry={() => props.onRefreshRecovery()}
          onReview={props.onDiscard}
        />
      )}

      {queryRefreshing && (
        <Text as="div" type="inherit" display="block"
          role="status"
          aria-label={t('group.modelEditor.loading')}
          xstyle={styles.refreshing}
        >
          <Icon icon={RefreshCw} size="xsm" />
        </Text>
      )}

      {(query.isPending && !query.data) || initialLoading ? (
        <Text as="div" type="inherit" display="block"
          role="status"
          aria-label={t('group.modelEditor.loading')}
          xstyle={styles.skeleton}
        >
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
          <Skeleton height={58} radius={2} />
        </Text>
      ) : query.isError && !query.data ? (
        <Text as="div" type="inherit" display="block" role="alert">
          <EmptyState
            title={t('group.modelEditor.loadFailed')}
            icon={<Icon icon={TriangleAlert} size="md" />}
            actions={
              <Button
                variant="secondary"
                size="sm"
                label={t('common.retry')}
                onClick={props.onQueryRetry}
              />
            }
          />
        </Text>
      ) : query.data ? (
        <>
          <GroupModelsTabContent {...props} />
        </>
      ) : null}

      {unsavedChangesDialog}
    </section>
  )
}

function GroupModelsTabContent(props: GroupModelsTabViewProps) {
  const {
    t,
    groupId,
    scheduleChannelId,
    supportsModelDiscovery,
    discoveryDrawerLabels,
    routeState,
    candidates,
    discoveryError,
    discoveryBaseURLSuggestion,
    pending,
    operationBlocked,
    syncDialogOpen,
    syncMode,
    syncDiff,
    syncConflicts,
    syncError,
    syncDisabled,
    syncDisabledReason,
    draft,
    conflicts,
    aliasEditorLabels,
    modelEditorRef,
    savedModelIDByKey,
    scheduleHrefFor,
    probeDialogs,
    currentModelIDs,
  } = props
  const {
    nativeProbeProtocols,
    probeProtocolOptions,
    probeProtocol,
    setProbeProtocol,
    probePending,
    probeRowTarget,
    probeRow,
    supportsModelFingerprint,
    fingerprintRowTarget,
    fingerprintRunning,
    fingerprintRow,
  } = props.probeProps
  return (
    <>
      <GroupModelTable
        modelEditorRef={modelEditorRef}
        draft={draft}
        conflicts={conflicts}
        aliasEditorLabels={aliasEditorLabels}
        createManualRow={props.onCreateManualRow}
        operationBlocked={operationBlocked}
        updateModels={props.onUpdateModels}
        scheduleChannelId={scheduleChannelId}
        groupId={groupId}
        savedModelIDByKey={savedModelIDByKey}
        scheduleHrefFor={scheduleHrefFor}
        nativeProbeProtocols={nativeProbeProtocols}
        probeProtocolOptions={probeProtocolOptions}
        probeProtocol={probeProtocol}
        setProbeProtocol={setProbeProtocol}
        probePending={probePending}
        probeRowTarget={probeRowTarget}
        probeRow={probeRow}
        supportsModelFingerprint={supportsModelFingerprint}
        fingerprintRowTarget={fingerprintRowTarget}
        fingerprintRunning={fingerprintRunning}
        fingerprintRow={fingerprintRow}
      />
      {probeDialogs}
      {supportsModelDiscovery && (
        <ModelDiscoveryDrawer
          open={routeState.discoveryOpen}
          candidates={candidates}
          currentIds={currentModelIDs}
          loading={pending === 'discover'}
          error={discoveryError}
          diagnostic={
            discoveryBaseURLSuggestion && (
              <InlineNotice tone="warning">
                {t('import.connection.baseURLSuggestionSettings', {
                  url: discoveryBaseURLSuggestion.base_url,
                  status: String(discoveryBaseURLSuggestion.status_code),
                })}
              </InlineNotice>
            )
          }
          labels={discoveryDrawerLabels}
          dismissible={!operationBlocked}
          blocked={operationBlocked}
          search={routeState.discoverySearch ?? ''}
          filter={routeState.discoveryFilter}
          onOpenChange={props.onDiscoveryOpenChange}
          onSearchChange={props.onDiscoverySearchChange}
          onFilterChange={props.onDiscoveryFilterChange}
          onRetry={props.onRequestDiscovery}
          onConfirm={props.onConfirmCandidates}
          footerActions={
            <Tooltip content={syncDisabledReason ?? ''}>
              <Button
                variant="secondary"
                size="sm"
                isDisabled={syncDisabled}
                onClick={props.onRequestSync}
                label={t('group.modelEditor.sync.action')}
              />
            </Tooltip>
          }
        />
      )}

      <GroupModelSyncDialog
        open={syncDialogOpen}
        mode={syncMode}
        additions={syncDiff.additions}
        removals={syncDiff.removals}
        conflicts={syncConflicts}
        pending={pending === 'sync'}
        error={syncError}
        onOpenChange={props.onSyncDialogOpenChange}
        onModeChange={props.onSyncModeChange}
        onConfirm={props.onConfirmSync}
      />

      <GroupModelsTabSaveControls {...props} />
    </>
  )
}

function ModelSaveStatus({
  savePending,
  savedFeedback,
  dirty,
  invalidRowCount,
  t,
}: {
  savePending: boolean
  savedFeedback: boolean
  dirty: boolean
  invalidRowCount: number
  t: ReturnType<typeof useT>
}) {
  return (
    <Text as="div" type="inherit" display="block">
      <ModelStatusText {...{ savePending, savedFeedback, dirty, invalidRowCount, t }} />
      <ModelStatusNote {...{ savePending, savedFeedback, dirty, invalidRowCount, t }} />
    </Text>
  )
}

function GroupModelsTabSaveControls(props: GroupModelsTabViewProps) {
  const {
    t,
    emptyConfirmOpen,
    pending,
    unified,
    dirty,
    savePending,
    saveBarError,
    savedFeedback,
    invalidRowCount,
    canSave,
    recovery,
  } = props
  return (
    <>
      <AlertDialog
        isOpen={emptyConfirmOpen}
        onOpenChange={props.onEmptyConfirmOpenChange}
        title={t('group.modelEditor.emptyConfirm.title')}
        description={t('group.modelEditor.emptyConfirm.description')}
        cancelLabel={t('group.modelEditor.emptyConfirm.cancel')}
        actionLabel={t('group.modelEditor.emptyConfirm.confirm')}
        actionVariant="destructive"
        isActionLoading={pending === 'save'}
        onAction={props.onEmptyConfirmAction}
      />

      {!unified && (
        <StickySaveBar
          appearance="ledger"
          errorPlacement="floating"
          alwaysVisible
          dirty={dirty}
          pending={savePending}
          status={saveBarError ? 'error' : savedFeedback ? 'saved' : 'idle'}
          error={saveBarError}
          errorActionLabel={invalidRowCount ? t('group.modelEditor.locateFirstInvalid') : ''}
          onErrorAction={props.onFocusFirstInvalid}
          statusContent={
            <ModelSaveStatus
              savePending={savePending}
              savedFeedback={savedFeedback}
              dirty={dirty}
              invalidRowCount={invalidRowCount}
              t={t}
            />
          }
          actions={
            <>
              <Button
                variant="ghost"
                size="sm"
                isDisabled={savePending || !dirty}
                onClick={props.onDiscard}
                label={t('common.discard')}
              />
              <Button
                size="sm"
                isDisabled={savePending || !canSave || (recovery !== null && recovery !== 'ready')}
                onClick={props.onRequestSave}
                label={t('group.modelEditor.save')}
              />
            </>
          }
        />
      )}
    </>
  )
}
