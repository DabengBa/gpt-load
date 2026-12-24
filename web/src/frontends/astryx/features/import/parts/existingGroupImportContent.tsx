import { Text } from '@astryxdesign/core'

import { pagePath } from '@shared/routing/page-routes'

import { InlineNotice } from '../../../components/InlineNotice'
import { groupSelectOptions, selectorPlaceholder } from './existingGroupImportModel'
import { styles } from './existingGroupImportStyles'
import {
  ExistingGroupCredentialsSection,
  ExistingGroupMeta,
  ExistingGroupOccupiedNotice,
  ExistingGroupQueryError,
  ExistingGroupSubmissionError,
  ExistingGroupTargetBody,
} from './existingGroupImportViews'
import type { ExistingGroupImportActions } from './useExistingGroupImportActions'
import type { ExistingGroupImportModel } from './useExistingGroupImportState'

type Model = ExistingGroupImportModel & ExistingGroupImportActions

export function ExistingGroupImportContent({ model }: { model: Model }) {
  const { t, selectedGroup } = model
  return (
    <>
      {model.occupied && selectedGroup && (
        <ExistingGroupOccupiedNotice
          message={t('import.existing.populated')}
          manageLabel={t('import.existing.manage')}
          manageHref={`${pagePath('groups')}/${selectedGroup.id}`}
        />
      )}
      <ExistingGroupSummaryState model={model} />
      <ExistingGroupCredentialPanel model={model} />
      <ExistingGroupImportFeedback model={model} />
    </>
  )
}

export function ExistingGroupTargetPanel({ model }: { model: Model }) {
  const { t, selectedGroup } = model
  return (
    <ExistingGroupTargetBody
      label={t('import.existing.groupLabel')}
      placeholder={selectorPlaceholder}
      placeholderLabel={t('import.existing.groupPlaceholder')}
      options={groupSelectOptions(model.targetGroups, t)}
      value={selectedGroup ? String(selectedGroup.id) : selectorPlaceholder}
      disabled={model.payloadLocked || model.targetGroups.length === 0}
      onSelect={(value) => void model.selectGroup(value)}
      meta={selectedGroup ? <ExistingGroupMetaPanel model={model} /> : null}
      missing={model.selectedGroupMissing ? <ExistingGroupMissingNotice model={model} /> : null}
    />
  )
}

function ExistingGroupMetaPanel({ model }: { model: Model }) {
  const { t, selectedGroup } = model
  if (!selectedGroup) return null
  return (
    <ExistingGroupMeta
      title={t('import.existing.groupMeta', {
        id: selectedGroup.id,
        models: selectedGroup.models.length,
      })}
      unchangedLabel={t('import.existing.groupUnchanged')}
      modelListURL={model.modelListURL}
      previewLabel={(url) => t('import.connection.modelListPreview', { url })}
    />
  )
}

function ExistingGroupMissingNotice({ model }: { model: Model }) {
  const { t } = model
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.missingGroup}>
      <InlineNotice tone="danger">
        {t('import.existing.groupNotFound', { id: model.targetGroupID ?? 0 })}
      </InlineNotice>
    </Text>
  )
}

function ExistingGroupSummaryState({ model }: { model: Model }) {
  const { t, selectedGroup, summaryQuery } = model
  if (!selectedGroup || (!summaryQuery.isPending && !summaryQuery.isError)) return null
  if (summaryQuery.isPending) return <Text as="div" type="inherit" display="block" role="status">{t('group.loading')}</Text>
  return (
    <ExistingGroupQueryError
      message={t('group.loadFailed')}
      retryLabel={t('common.retry')}
      onRetry={() => void summaryQuery.refetch()}
    />
  )
}

function ExistingGroupCredentialPanel({ model }: { model: Model }) {
  const { t, selectedGroup } = model
  if (model.occupied) return null
  return (
    <ExistingGroupCredentialsSection
      textarea={{
        value: model.credentials,
        channel: model.selectedChannel,
        disabled:
          model.payloadLocked ||
          model.summaryQuery.data === undefined ||
          model.summaryQuery.isError ||
          model.summaryQuery.isFetching,
        showHeaderDescription: false,
        storageDescription: t('import.existing.credentialStorageNotice'),
        rows: 8,
        onChange: model.updateCredentials,
      }}
      testable={model.baseURLTestable}
      testLabel={t('import.existing.testAddress')}
      testPending={model.baseURLTestPending}
      testDisabled={model.payloadLocked || model.credential === null}
      onTest={model.startBaseURLTest}
      testStatus={model.baseURLTestStatus}
      statusMessage={
        model.baseURLTestStatus ? t(`group.settings.baseURLHint.${model.baseURLTestStatus}`) : ''
      }
      suggestion={model.baseURLSuggestion}
      suggestionTone={model.baseURLSuggestion?.status_code === 200 ? 'success' : 'warning'}
      suggestionMessage={
        model.baseURLSuggestion
          ? t('import.connection.baseURLSuggestionSettings', {
              url: model.baseURLSuggestion.base_url,
              status: String(model.baseURLSuggestion.status_code),
            })
          : ''
      }
      openSettingsLabel={t('import.existing.openSettings')}
      openSettingsHref={`${pagePath('groups')}/${selectedGroup?.id ?? ''}?tab=settings`}
    />
  )
}

function ExistingGroupImportFeedback({ model }: { model: Model }) {
  const { t, channelsQuery } = model
  return (
    <>
      {model.selectedGroup && channelsQuery.isError && channelsQuery.data === undefined && (
        <ExistingGroupQueryError
          message={t('import.presets.loadFailed')}
          retryLabel={t('common.retry')}
          onRetry={() => void channelsQuery.refetch()}
        />
      )}
      {model.submissionErrorMessage && (
        <ExistingGroupSubmissionError
          message={model.submissionErrorMessage}
          errorRef={model.submissionErrorRef}
        />
      )}
    </>
  )
}
