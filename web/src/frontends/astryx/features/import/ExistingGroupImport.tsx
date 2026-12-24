import { Text } from '@astryxdesign/core'

import type { ExistingGroupImportDraft } from '@shared/domain/import/model-draft'
import {
  ExistingGroupImportContent,
  ExistingGroupTargetPanel,
} from './parts/existingGroupImportContent'
import {
  ExistingGroupFooter,
  ExistingGroupIntro,
  ExistingGroupOperationNotice,
  ExistingGroupTargetSection,
} from './parts/existingGroupImportViews'
import { useExistingGroupImportState } from './parts/useExistingGroupImportState'
import { useExistingGroupImportActions } from './parts/useExistingGroupImportActions'

import { styles } from './parts/existingGroupImportStyles'

/**
 * Configure an empty group. The stable operation survives mode switches and page
 * remounts; the URL carries `mode=existing&group_id=N`.
 */
export function ExistingGroupImport({
  initialDraft,
}: {
  initialDraft?: ExistingGroupImportDraft | null
}) {
  const model = useExistingGroupImportState({ initialDraft })
  const actions = useExistingGroupImportActions(model)
  const contentModel = { ...model, ...actions }
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.root}>
      <ExistingGroupOperationNotice
        noticeKey={model.operationNoticeKey}
        resourceIdentity={model.operationResourceIdentity}
        canRetry={model.snapshot.canRetry}
        canAbandon={model.payloadLocked && !model.pending}
        pending={model.pending}
        onRetry={() => void actions.executeImportOperation()}
        onAbandon={() => void actions.abandonOperation()}
      />
      <ExistingGroupIntro message={model.t('import.existing.description')} />
      <ExistingGroupTargetSection
        title={model.t('import.existing.title')}
        groupCount={
          model.groupsQuery.data === undefined
            ? undefined
            : model.t('import.existing.groupCount', { count: model.targetGroups.length })
        }
        refreshing={model.groupsRefreshing}
        refreshingMessage={model.t('import.existing.groupsLoading')}
        loading={
          (model.groupsQuery.isPending && model.groupsQuery.data === undefined) ||
          model.groupsLoading
        }
        loadingLabel={model.t('import.existing.groupsLoading')}
        queryError={model.groupsQuery.isError && model.groupsQuery.data === undefined}
        failedMessage={model.t('import.existing.groupsFailed')}
        retryLabel={model.t('common.retry')}
        onRetry={() => void model.groupsQuery.refetch()}
        stale={model.groupsQuery.isError}
        staleMessage={model.t('import.existing.groupsStale')}
        empty={model.targetGroups.length === 0}
        emptyMessage={model.t('import.existing.groupsEmpty')}
      >
        <ExistingGroupTargetPanel model={contentModel} />
      </ExistingGroupTargetSection>
      <ExistingGroupImportContent model={contentModel} />
      {!model.occupied && (
        <ExistingGroupFooter
          summary={model.actionSummary}
          help={model.t('import.existing.actionHelp')}
          pending={model.pending}
          canSubmit={model.canSubmit}
          submitLabel={model.t('import.existing.submit')}
          onSubmit={() => void actions.submit()}
        />
      )}
      {model.unsavedChanges.dialog}
    </Text>
  )
}
