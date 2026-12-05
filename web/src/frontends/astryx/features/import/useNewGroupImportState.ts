import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { useEffect, useRef, useState } from 'react'

import { channelsQueryOptions, type ChannelDto } from '@shared/control/resources/channels'
import {
  type CredentialValidationData,
  type ModelDiscoveryBaseURLSuggestion,
  type SameTargetConflictData,
} from '@shared/control/resources/groups'
import type { ModelCandidate } from '@shared/control/resources/providers'
import type { MessageId } from '@shared/i18n/message-ids'

import type { SharedRouteQuery } from '@shared/routing/route-query'
import { parseImportRouteQuery } from '@shared/routing/import-route'
import { type ModelNameConflict } from '@shared/domain/models/model-draft'
import { type ImportDraft } from '@shared/domain/import/model-draft'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'

import type { ModelAliasEditorHandle } from '../models/ModelAliasEditor'
import { useImportOperationOwner, useOperationSnapshot } from './import-operation'
import { cloneDraft, freshDraft, sameTargetConflict } from './newGroupImportDraft'
import { useImportFormState } from './newGroupImportFormState'

export function useNewGroupImportState({ initialDraft }: { initialDraft?: ImportDraft | null }) {
  const services = useAppServices()
  const apiClient = services.apiClient
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const t = useT()
  const toast = services.toast
  const { rawSearch } = useRouterState({
    select: (state) => ({ rawSearch: state.location.search as SharedRouteQuery }),
  })
  const routeState = parseImportRouteQuery(rawSearch)

  const owner = useImportOperationOwner()
  const createOperation = owner.createGroup
  const createSnap = useOperationSnapshot(createOperation)

  // Classic setup: a confirmed outcome clears before first paint — confirmed
  // never maps to a notice key, so a mount-effect reset is invisible.
  const mountedRef = useRef(true)
  useEffect(() => {
    mountedRef.current = true
    if (createOperation.getSnapshot().outcome?.kind === 'confirmed') createOperation.reset()
    return () => {
      mountedRef.current = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mount only
  }, [])

  const [initialOperationDraft] = useState(
    () => createOperation.getSnapshot().operation?.payload.draft ?? null,
  )
  const isFreshNewGroup = initialOperationDraft === null && initialDraft == null
  const [draft, setDraft] = useState<ImportDraft>(() =>
    cloneDraft(initialOperationDraft ?? initialDraft ?? freshDraft()),
  )
  // Classic `defaultDraft` baseline: freshDraft() JSON mutated by
  // default-channel adoption — recovered/locked drafts never match it and
  // stay dirty.
  const [siteAccessToken, setSiteAccessToken] = useState('')
  const [errorKey, setErrorKey] = useState('')
  const [credentialValidation, setCredentialValidation] = useState<CredentialValidationData | null>(
    null,
  )
  const [completed, setCompleted] = useState(false)
  const formState = useImportFormState({
    initialDraft,
    draft,
    siteAccessToken,
    completed,
    mutationPending: createSnap.pending,
    setDraft,
    setErrorKey,
    setCredentialValidation,
  })
  return {
    services,
    apiClient,
    queryClient,
    navigate,
    t,
    toast,
    routeState,
    owner,
    createOperation,
    createSnap,
    mountedRef,
    isFreshNewGroup,
    draft,
    setDraft,
    siteAccessToken,
    setSiteAccessToken,
    errorKey,
    setErrorKey,
    credentialValidation,
    setCredentialValidation,
    completed,
    setCompleted,
    formState,
  }
}

export function useNewGroupImportFields({
  formState,
  draft,
  isFreshNewGroup,
  apiClient,
  routeState,
  createOperation,
}: Pick<
  ReturnType<typeof useNewGroupImportState>,
  'formState' | 'draft' | 'isFreshNewGroup' | 'apiClient' | 'routeState' | 'createOperation'
>) {
  const nextModelKeyRef = useRef(Math.max(0, ...draft.models.map(({ key }) => key)) + 1)
  const [discoveryCandidates, setDiscoveryCandidates] = useState<ModelCandidate[]>([])
  const [shouldApplyDefaultChannel, setShouldApplyDefaultChannel] = useState(isFreshNewGroup)
  const allChannelsQuery = useQuery(channelsQueryOptions(apiClient, ''))
  const allChannels = allChannelsQuery.data?.items ?? []
  const allChannelsStable = allChannels
  const [selectedChannelCache, setSelectedChannelCache] = useState<ChannelDto | null>(null)
  const selectedChannel: ChannelDto | null =
    allChannelsStable.find(({ channel_id }) => channel_id === draft.channel_id) ??
    (selectedChannelCache?.channel_id === draft.channel_id ? selectedChannelCache : null)

  const [discoveryErrorKey, setDiscoveryErrorKey] = useState<MessageId | ''>('')
  const [discoveryLoading, setDiscoveryLoading] = useState(false)
  const [discoveryBaseURLSuggestion, setDiscoveryBaseURLSuggestion] =
    useState<ModelDiscoveryBaseURLSuggestion | null>(null)
  const discoveryDrawerOpen = routeState.panel === 'discovery'
  const modelEditorRef = useRef<ModelAliasEditorHandle>(null)
  const [connectionParsedSuccess, setConnectionParsedSuccess] = useState(false)
  const submissionErrorRef = useRef<HTMLDivElement>(null)
  const [errorFocusToken, setErrorFocusToken] = useState(0)
  useEffect(() => {
    if (errorFocusToken > 0) submissionErrorRef.current?.focus()
  }, [errorFocusToken])
  const [conflict, setConflict] = useState<SameTargetConflictData | null>(() =>
    sameTargetConflict(createOperation.getSnapshot().lastError),
  )
  const [serverModelConflicts, setServerModelConflicts] = useState<ModelNameConflict[]>([])

  return {
    ...formState,
    nextModelKeyRef,
    discoveryCandidates,
    setDiscoveryCandidates,
    shouldApplyDefaultChannel,
    setShouldApplyDefaultChannel,
    allChannelsQuery,
    allChannelsStable,
    selectedChannel,
    setSelectedChannelCache,
    discoveryErrorKey,
    setDiscoveryErrorKey,
    discoveryLoading,
    setDiscoveryLoading,
    discoveryBaseURLSuggestion,
    setDiscoveryBaseURLSuggestion,
    discoveryDrawerOpen,
    modelEditorRef,
    connectionParsedSuccess,
    setConnectionParsedSuccess,
    submissionErrorRef,
    setErrorFocusToken,
    conflict,
    setConflict,
    serverModelConflicts,
    setServerModelConflicts,
  }
}
