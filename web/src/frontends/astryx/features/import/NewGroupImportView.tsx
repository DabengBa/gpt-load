import { Text } from '@astryxdesign/core'
import type { useNewGroupImport } from './NewGroupImport'
import { NewGroupImportDiscovery } from './NewGroupImportDiscovery'
import { NewGroupImportConflict } from './NewGroupImportConflict'
import { ImportOperationNotice } from './ImportOperationNotice'
import { styles } from './newGroupImportStyles'
import {
  ChannelStep,
  CreateSaveBar,
  CredentialsStep,
  ModelsStep,
  SubmissionError,
} from './newGroupImportSteps'

export function NewGroupImportView(props: ReturnType<typeof useNewGroupImport>) {
  const {
    operationNoticeKey,
    operationResourceIdentity,
    canRetryOperation,
    payloadLocked,
    mutationPending,
    retryOperation,
    abandonOperation,
    draft,
    selectedChannel,
    allChannelsStable,
    allChannelsQuery,
    channelStepState,
    channelStepSummary,
    visibleParamError,
    paramErrors,
    siteAccessToken,
    discoveryBaseURLSuggestion,
    selectChannel,
    setChannelParam,
    touchChannelParam,
    setDraft,
    applyBaseURLSuggestion,
    setSiteAccessToken,
    credentialStepTitle,
    credentialStepState,
    credentialStepSummary,
    connectionParsedSuccess,
    modelStepState,
    modelStepSummary,
    discoveryLoading,
    canDiscover,
    hasVisibleModelErrors,
    revealAllModelErrors,
    modelConflicts,
    aliasEditorLabels,
    modelEditorRef,
    routeState,
    requestDiscovery,
    addManualModel,
    createManualRow,
    modelTouch,
    updateModels,
    setModelSearch,
    submissionErrorMessage,
    modelValidity,
    submissionErrorRef,
    focusFirstInvalidModel,
    canCreate,
    createStatusTitle,
    createStatusDescription,
    submitCreate,
    unsavedChanges,
  } = props
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.root}>
      <Text as="div" type="inherit" display="block" xstyle={styles.notice}>
        <ImportOperationNotice
          messageKey={operationNoticeKey}
          resourceIdentity={operationResourceIdentity}
          canRetry={canRetryOperation}
          canAbandon={payloadLocked && !mutationPending}
          pending={mutationPending}
          onRetry={() => void retryOperation()}
          onAbandon={() => void abandonOperation()}
        />
      </Text>

      <Text as="div" type="inherit" display="block" xstyle={styles.steps}>
        <ChannelStep
          draft={draft}
          channel={selectedChannel}
          channels={allChannelsStable}
          loading={allChannelsQuery.isFetching}
          error={allChannelsQuery.isError}
          stepState={channelStepState}
          stepSummary={channelStepSummary}
          visibleParamError={visibleParamError}
          paramErrors={paramErrors}
          siteAccessToken={siteAccessToken}
          baseURLSuggestion={discoveryBaseURLSuggestion}
          disabled={payloadLocked}
          onRetryChannels={() => void allChannelsQuery.refetch()}
          onSelectChannel={selectChannel}
          onParamChange={setChannelParam}
          onParamBlur={touchChannelParam}
          onProxyChange={(proxy) => setDraft((current) => ({ ...current, proxy }))}
          onBaseURLSuggestion={applyBaseURLSuggestion}
          onNameChange={(value) => setDraft((current) => ({ ...current, name: value }))}
          onProviderUrlChange={(value) =>
            setDraft((current) => ({ ...current, provider_url: value }))
          }
          onSiteUserIdChange={(value) =>
            setDraft((current) => ({ ...current, site_user_id: value }))
          }
          onSiteAccessTokenChange={setSiteAccessToken}
        />

        <CredentialsStep
          draft={draft}
          channel={selectedChannel}
          title={credentialStepTitle}
          stepState={credentialStepState}
          stepSummary={credentialStepSummary}
          parsedSuccess={connectionParsedSuccess}
          disabled={payloadLocked}
          onChange={(credentials) => setDraft((current) => ({ ...current, credentials }))}
        />

        <ModelsStep
          models={draft.models}
          stepState={modelStepState}
          stepSummary={modelStepSummary}
          showDiscovery={selectedChannel?.capabilities.model_discovery ?? false}
          discoveryLoading={discoveryLoading}
          canDiscover={canDiscover}
          disabled={payloadLocked}
          hasVisibleErrors={hasVisibleModelErrors}
          modelTouch={revealAllModelErrors ? undefined : modelTouch}
          conflicts={modelConflicts}
          labels={aliasEditorLabels}
          editorRef={modelEditorRef}
          modelSearch={routeState.modelSearch ?? ''}
          onDiscover={requestDiscovery}
          onAddManual={() => void addManualModel()}
          onCreateManualRow={createManualRow}
          onModelsChange={updateModels}
          onSearchChange={setModelSearch}
        />
      </Text>

      <SubmissionError
        message={submissionErrorMessage}
        canLocate={modelValidity.invalidIndexes.size > 0}
        errorRef={submissionErrorRef}
        onLocate={() => void focusFirstInvalidModel()}
      />

      <CreateSaveBar
        pending={mutationPending}
        canCreate={canCreate}
        dirty={!canCreate && !mutationPending}
        indeterminate={Boolean(operationNoticeKey)}
        title={createStatusTitle}
        description={createStatusDescription}
        onCreate={() => void submitCreate()}
      />

      <NewGroupImportDiscovery {...props} />

      <NewGroupImportConflict {...props} />
      {unsavedChanges.dialog}
    </Text>
  )
}
