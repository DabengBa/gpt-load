import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { useCallback, useEffect, useRef, useState } from 'react'

import { channelsQueryOptions } from '@shared/control/resources/channels'
import {
  groupOptionsQueryOptions,
  groupSummaryQueryOptions,
  type CredentialValidationData,
} from '@shared/control/resources/groups'
import { parseImportRouteQuery } from '@shared/routing/import-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import type { ExistingGroupImportDraft } from '@shared/domain/import/model-draft'

import { useStableLoading } from '../../../app/collection-loading'
import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { useUnsavedChanges } from '../../../app/use-unsaved-changes'
import { readSingleCredential } from '../single-credential-input'
import { useImportOperationOwner, useOperationSnapshot } from '../import-operation'

import {
  findSelectedChannel,
  operationNotice,
  readRouteGroupID,
  selectedGroupModelListURL,
} from './existingGroupImportModel'
import {
  buildExistingGroupSubmissionErrorMessage,
  computeExistingGroupSubmitState,
} from './existingGroupImportSubmission'
import { clearBaseURLTest, type BaseURLTestState } from './existingGroupImportBaseURLTest'
import { useBaseURLTestSync } from './useBaseURLTestSync'

export function useExistingGroupImportState({
  initialDraft,
}: {
  initialDraft?: ExistingGroupImportDraft | null
}) {
  const services = useAppServices()
  const apiClient = services.apiClient
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const t = useT()
  const { rawSearch } = useRouterState({
    select: (state) => ({ rawSearch: state.location.search as SharedRouteQuery }),
  })

  const owner = useImportOperationOwner()
  const operation = owner.importCredentials
  const snapshot = useOperationSnapshot(operation)

  const [completed, setCompleted] = useState(false)
  const [errorKey, setErrorKey] = useState('')
  const [baseURLTestStatus, setBaseURLTestStatus] = useState<'success' | 'error' | null>(null)
  const submissionErrorRef = useRef<HTMLDivElement>(null)
  const [errorFocusToken, setErrorFocusToken] = useState(0)
  useEffect(() => {
    if (errorFocusToken > 0) submissionErrorRef.current?.focus()
  }, [errorFocusToken])

  const mountedRef = useRef(true)
  useEffect(() => {
    mountedRef.current = true
    if (operation.getSnapshot().outcome?.kind === 'confirmed') operation.reset()
    return () => {
      mountedRef.current = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mount only
  }, [])

  const [credentialsSnapshot, setCredentialsSnapshot] = useState(() => {
    const stableDraft = operation.getSnapshot().operation?.payload.draft
    const value =
      stableDraft?.mode === 'existing' ? stableDraft.credentials : (initialDraft?.credentials ?? '')
    return { value, validation: null as CredentialValidationData | null }
  })
  const credentials = credentialsSnapshot.value
  const credentialValidation = credentialsSnapshot.validation
  function updateCredentials(value: string): void {
    setCredentialsSnapshot({ value, validation: null })
  }

  const pending = snapshot.pending
  const payloadLocked = snapshot.operation !== null
  const outcome = snapshot.outcome
  const { noticeKey: operationNoticeKey, resourceIdentity: operationResourceIdentity } =
    operationNotice(outcome)

  const routeGroupID = readRouteGroupID(rawSearch)
  const operationGroupID = snapshot.operation?.payload.groupID
  const targetGroupID = operationGroupID ?? routeGroupID
  const summaryQuery = useQuery(groupSummaryQueryOptions(apiClient, targetGroupID))
  const hasCredential = summaryQuery.data?.credential_configured === true

  const groupsQuery = useQuery(groupOptionsQueryOptions(apiClient))
  const channelsQuery = useQuery(channelsQueryOptions(apiClient, ''))
  const groupsLoading = useStableLoading(groupsQuery.isPending && groupsQuery.data === undefined)
  const groupsRefreshing = groupsQuery.data !== undefined && groupsQuery.isFetching

  const selectedGroup =
    targetGroupID === undefined
      ? null
      : (groupsQuery.data?.find((group) => group.id === targetGroupID) ?? null)
  const targetGroups = groupsQuery.data ?? []
  const occupied = hasCredential
  const selectedChannel = findSelectedChannel(selectedGroup, channelsQuery.data?.items)
  const modelListURL = selectedGroupModelListURL(selectedGroup, selectedChannel)
  const selectedGroupMissing =
    targetGroupID !== undefined && groupsQuery.data !== undefined && selectedGroup === null

  const { credential } = readSingleCredential(credentials)
  const baseURLTestable =
    summaryQuery.data?.credential_configured === false &&
    !summaryQuery.isError &&
    !summaryQuery.isFetching &&
    selectedChannel?.capabilities.model_discovery === true
  const submitState = computeExistingGroupSubmitState({
    payloadLocked,
    pending,
    selectedGroup,
    selectedChannel,
    summaryCredentialConfigured: summaryQuery.data?.credential_configured,
    summaryError: summaryQuery.isError,
    summaryFetching: summaryQuery.isFetching,
    credential,
    completed,
    credentials,
    selectedGroupName: selectedGroup?.name,
    t,
  })
  const { canSubmit, dirty, actionSummary } = submitState
  const submissionErrorMessage = buildExistingGroupSubmissionErrorMessage(
    credentialValidation,
    errorKey,
    t,
  )

  const unsavedChanges = useUnsavedChanges({
    dirty,
    blocked: pending,
    allowRouteUpdate: (current, next) =>
      next.pathname === current.pathname &&
      parseImportRouteQuery(next.search as SharedRouteQuery).mode === 'existing' &&
      parseImportRouteQuery(current.search as SharedRouteQuery).mode === 'existing',
  })

  const recoveryDraftRef = useRef(() => null as ExistingGroupImportDraft | null)
  useEffect(() => {
    recoveryDraftRef.current = () =>
      completed
        ? null
        : operation.getSnapshot().operation?.payload.draft.mode === 'existing'
          ? (operation.getSnapshot().operation?.payload.draft as ExistingGroupImportDraft)
          : {
              mode: 'existing',
              group_id: targetGroupID ?? null,
              credentials,
            }
  })
  useEffect(
    () => services.importRecovery.register(() => recoveryDraftRef.current()),
    [services.importRecovery],
  )

  const baseURLTestSignature = JSON.stringify([
    selectedGroup?.id,
    selectedGroup?.channel_id,
    selectedGroup?.params,
    credentials,
    payloadLocked,
    baseURLTestable,
  ])
  const [baseURLTestState, setBaseURLTestState] = useState<BaseURLTestState>(() =>
    clearBaseURLTest(baseURLTestSignature),
  )
  const baseURLTestPending = baseURLTestState.pending
  const baseURLSuggestion = baseURLTestState.suggestion
  const baseURLTestControllerRef = useRef<AbortController | undefined>(undefined)
  const baseURLTestIdentityRef = useRef(0)

  useEffect(() => () => baseURLTestControllerRef.current?.abort(), [])

  const invalidateBaseURLTest = useCallback(() => {
    baseURLTestControllerRef.current?.abort()
    baseURLTestControllerRef.current = undefined
    baseURLTestIdentityRef.current += 1
    setBaseURLTestState((current) => ({
      ...current,
      pending: false,
      suggestion: null,
      status: null,
    }))
  }, [])
  useBaseURLTestSync({
    signature: baseURLTestSignature,
    onInvalidate: invalidateBaseURLTest,
  })

  return {
    services,
    apiClient,
    queryClient,
    navigate,
    t,
    owner,
    operation,
    snapshot,
    completed,
    setCompleted,
    errorKey,
    setErrorKey,
    baseURLTestStatus,
    setBaseURLTestStatus,
    submissionErrorRef,
    errorFocusToken,
    setErrorFocusToken,
    credentials,
    credentialValidation,
    updateCredentials,
    setCredentialsSnapshot,
    pending,
    payloadLocked,
    outcome,
    operationNoticeKey,
    operationResourceIdentity,
    routeGroupID,
    targetGroupID,
    summaryQuery,
    hasCredential,
    groupsQuery,
    channelsQuery,
    groupsLoading,
    groupsRefreshing,
    selectedGroup,
    targetGroups,
    occupied,
    selectedChannel,
    modelListURL,
    selectedGroupMissing,
    credential,
    baseURLTestable,
    canSubmit,
    dirty,
    actionSummary,
    submissionErrorMessage,
    unsavedChanges,
    baseURLTestSignature,
    baseURLTestControllerRef,
    baseURLTestIdentityRef,
    baseURLTestState,
    setBaseURLTestState,
    baseURLTestPending,
    baseURLSuggestion,
    mountedRef,
  }
}

export type ExistingGroupImportModel = ReturnType<typeof useExistingGroupImportState>
