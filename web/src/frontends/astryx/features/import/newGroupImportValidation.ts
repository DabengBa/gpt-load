import type { CredentialValidationData } from '@shared/control/resources/groups'
import type { ChannelDto } from '@shared/control/resources/channels'
import {
  findModelNameConflicts,
  modelDraftValidity,
  type ModelAliasEditorLabels,
  type ModelDiscoveryDrawerLabels,
  type ModelNameConflict,
} from '@shared/domain/models/model-draft'
import { toGroupModels, type ImportDraft } from '@shared/domain/import/model-draft'
import type { MessageId } from '@shared/i18n/message-ids'
import { isValidProviderUrlForWrite } from '@shared/domain/groups/settings/group-settings-patch'
import { isValidUpstreamBaseURL } from '@shared/lib/upstream-base-url'

import type { useT } from '../../app/i18n'
import { readSingleCredential } from './single-credential-input'

type T = ReturnType<typeof useT>

export interface ImportValidation {
  credentialCount: number
  invalidCredential: boolean
  credentialInputError: string | null
  allParamErrors: Record<string, string>
  paramErrors: Record<string, string>
  visibleParamError: string
  paramsError: string
  structuredCredentials: boolean
  modelConflicts: ModelNameConflict[]
  modelValidity: ReturnType<typeof modelDraftValidity>
  hasVisibleModelErrors: boolean
  modelValidationSummary: string
  submissionErrorMessage: string
  siteAccessIncomplete: boolean
  providerUrlInvalid: boolean
  submitBlockedReason: string
  canDiscover: boolean
  canCreate: boolean
  currentModelIDs: string[]
  summary: string
}

export interface ImportStepStates {
  channelStepState: 'error' | 'ready' | 'active'
  channelStepSummary: string
  credentialStepState: 'error' | 'ready' | 'active' | 'pending'
  credentialStepTitle: string
  credentialStepSummary: string
  modelStepState: 'error' | 'optional'
  modelStepSummary: string
}

export function buildAliasEditorLabels(t: T): ModelAliasEditorLabels {
  return {
    tableLabel: t('import.models.tableLabel'),
    id: t('import.models.id'),
    alias: t('import.models.alias'),
    thirdColumn: t('import.models.source'),
    actions: t('import.models.actions'),
    search: t('import.models.search'),
    searchLabel: t('import.models.searchLabel'),
    clearSearch: t('import.models.clearSearch'),
    aliasFor: (id) => t('import.models.aliasFor', { id }),
    aliasPlaceholder: t('import.models.aliasPlaceholder'),
    removeFor: (id) => t('import.models.removeFor', { id }),
    manualId: t('import.models.manualId'),
    manualIdRequired: t('import.models.manualIdRequired'),
    add: t('import.models.add'),
    addInline: t('import.models.addInline'),
    count: (count) => t('import.models.count', { count }),
    empty: t('import.models.empty'),
    noMatches: t('import.models.noMatches'),
    nameConflict: (name) => t('import.models.nameConflict', { name }),
    weight: t('import.models.weight'),
    priority: t('import.models.priority'),
    weightDisabled: t('import.models.weightDisabled'),
    invalidWeight: t('import.models.invalidWeight'),
    invalidPriority: t('import.models.invalidPriority'),
    zeroShare: t('import.models.zeroShareSummary'),
  }
}

export function buildDiscoveryDrawerLabels(t: T): ModelDiscoveryDrawerLabels {
  return {
    title: t('import.models.drawer.title'),
    description: t('import.models.drawer.description'),
    close: t('import.models.drawer.close'),
    loading: t('import.models.drawer.loading'),
    search: t('import.models.drawer.search'),
    clearSearch: t('import.models.clearSearch'),
    filterLabel: t('import.models.drawer.filterLabel'),
    filterUnadded: t('import.models.drawer.filterUnadded'),
    filterAll: t('import.models.drawer.filterAll'),
    alreadyAdded: t('import.models.drawer.alreadyAdded'),
    unadded: t('import.models.drawer.unadded'),
    noMatches: t('import.models.drawer.noMatches'),
    empty: t('import.models.drawer.empty'),
    selected: (count) => t('import.models.drawer.selected', { count }),
    selectedDetail: (selected, available) =>
      t('import.models.drawer.selectedDetail', { selected, available }),
    legendLabel: t('import.models.drawer.legendLabel'),
    pricingLegend: t('import.models.drawer.pricingLegend'),
    selectAll: t('import.models.drawer.selectAll'),
    deselectAll: t('import.models.drawer.deselectAll'),
    retry: t('common.retry'),
    cancel: t('common.cancel'),
    confirm: t('import.models.drawer.confirm'),
    pricingStatus: {
      pending: t('import.models.pricing.pending'),
      configured: t('import.models.pricing.configured'),
    },
    pricingDiscovered: (source) => t('import.models.pricing.discovered', { source }),
    sources: {
      catalog: t('import.models.sources.catalog'),
      live: t('import.models.sources.live'),
    },
  }
}

function credentialState(draft: ImportDraft, channel: ChannelDto | null) {
  const { credential, error } = readSingleCredential(draft.credentials)
  return {
    credentialCount: credential === null ? 0 : 1,
    credentialInputError: error,
    invalidCredential: error !== null && error !== 'required',
    structuredCredentials:
      channel !== null &&
      (channel.credential_fields.length !== 1 || channel.credential_fields[0]?.key !== 'api_key'),
  }
}

function paramState(
  draft: ImportDraft,
  channel: ChannelDto | null,
  proxyError: string,
  paramTouched: Record<string, boolean>,
  t: T,
) {
  const allParamErrors: Record<string, string> = {}
  if (channel) {
    for (const field of channel.param_fields) {
      const value = draft.params[field.key]?.trim() ?? ''
      if (field.required && !value) {
        allParamErrors[field.key] = t('import.connection.paramRequired', { name: field.label })
        continue
      }
      if (field.input_kind === 'url' && value && !isValidUpstreamBaseURL(value)) {
        allParamErrors[field.key] = t('import.connection.urlError')
      }
    }
  }
  const paramErrors = Object.fromEntries(
    Object.entries(allParamErrors).filter(([key]) => paramTouched[key]),
  )
  const visibleParamError = Object.values(paramErrors)[0] ?? proxyError
  const paramsError =
    channel === null
      ? t('import.presets.channelRequired')
      : (Object.values(allParamErrors)[0] ?? proxyError)
  return { allParamErrors, paramErrors, visibleParamError, paramsError }
}

function modelState(
  draft: ImportDraft,
  serverModelConflicts: ModelNameConflict[],
  visibleModelInvalidIndexes: Set<number>,
  revealAllModelErrors: boolean,
  t: T,
) {
  const modelConflicts = serverModelConflicts.length
    ? serverModelConflicts
    : findModelNameConflicts(toGroupModels(draft.models))
  const modelValidity = modelDraftValidity(draft.models, modelConflicts)
  const hasVisibleModelErrors =
    visibleModelInvalidIndexes.size > 0 ||
    (revealAllModelErrors && modelValidity.invalidIndexes.size > 0)
  const modelValidationSummary = [
    modelConflicts.length ? t('import.models.conflictSummary') : '',
    modelValidity.emptyIDIndexes.size ? t('import.models.manualIdRequired') : '',
  ]
    .filter(Boolean)
    .join(' · ')
  return { modelConflicts, modelValidity, hasVisibleModelErrors, modelValidationSummary }
}

export function computeImportValidation(options: {
  draft: ImportDraft
  siteAccessToken: string
  selectedChannel: ChannelDto | null
  proxyError: string
  connectionMappingBlocked: boolean
  serverModelConflicts: ModelNameConflict[]
  visibleModelInvalidIndexes: Set<number>
  revealAllModelErrors: boolean
  credentialValidation: CredentialValidationData | null
  errorKey: string
  payloadLocked: boolean
  mutationPending: boolean
  paramTouched: Record<string, boolean>
  t: T
}): ImportValidation {
  const {
    draft,
    siteAccessToken,
    selectedChannel,
    proxyError,
    connectionMappingBlocked,
    serverModelConflicts,
    visibleModelInvalidIndexes,
    revealAllModelErrors,
    credentialValidation,
    errorKey,
    payloadLocked,
    mutationPending,
    paramTouched,
    t,
  } = options
  const credential = credentialState(draft, selectedChannel)
  const params = paramState(draft, selectedChannel, proxyError, paramTouched, t)
  const models = modelState(
    draft,
    serverModelConflicts,
    visibleModelInvalidIndexes,
    revealAllModelErrors,
    t,
  )
  const siteAccessIncomplete =
    Boolean(draft.site_user_id.trim() || siteAccessToken.trim()) &&
    !(draft.site_user_id.trim() && siteAccessToken.trim() && draft.provider_url.trim())
  const providerUrlInvalid =
    !!draft.provider_url.trim() && !isValidProviderUrlForWrite(draft.provider_url)
  const submitBlockedReason = (() => {
    if (payloadLocked || mutationPending) return ''
    if (providerUrlInvalid) return t('group.settings.base.providerUrlError')
    if (siteAccessIncomplete) return t('siteAccessIncomplete')
    if (params.paramsError) {
      if (selectedChannel === null) return t('import.presets.channelRequired')
      return params.visibleParamError || t('import.steps.channel.incomplete')
    }
    if (credential.credentialInputError)
      return t(`import.credentials.${credential.credentialInputError}`)
    if (models.modelValidity.invalidIndexes.size) return t('import.models.resolveErrors')
    return ''
  })()
  const canDiscover =
    selectedChannel?.capabilities.model_discovery === true &&
    !payloadLocked &&
    !params.paramsError &&
    !connectionMappingBlocked &&
    credential.credentialCount > 0
  const canCreate =
    !payloadLocked &&
    !mutationPending &&
    !params.paramsError &&
    !connectionMappingBlocked &&
    !providerUrlInvalid &&
    !siteAccessIncomplete &&
    credential.credentialCount > 0 &&
    models.modelValidity.invalidIndexes.size === 0
  const submissionErrorMessage =
    (models.hasVisibleModelErrors ? models.modelValidationSummary : '') ||
    (credentialValidation
      ? t('import.credentials.validation', {
          entry: credentialValidation.entry,
          field: credentialValidation.field,
          reason: t(
            `import.credentials.validationReasons.${credentialValidation.reason_code}` as MessageId,
          ),
        })
      : errorKey
        ? t(errorKey as MessageId)
        : '')
  const modelCount = draft.models.length
  return {
    ...credential,
    ...params,
    ...models,
    submissionErrorMessage,
    siteAccessIncomplete,
    providerUrlInvalid,
    submitBlockedReason,
    canDiscover,
    canCreate,
    currentModelIDs: draft.models.map(({ id }) => id.trim()).filter(Boolean),
    summary: t(modelCount ? 'import.summary' : 'import.summaryOptional', {
      credentials: credential.credentialCount,
      models: modelCount,
    }),
  }
}

export function computeImportStepStates(options: {
  draft: ImportDraft
  selectedChannel: ChannelDto | null
  paramsError: string
  visibleParamError: string
  credentialCount: number
  credentialInputError: string | null
  invalidCredential: boolean
  credentialValidation: CredentialValidationData | null
  structuredCredentials: boolean
  hasVisibleModelErrors: boolean
  t: T
}): ImportStepStates {
  const {
    draft,
    selectedChannel,
    paramsError,
    visibleParamError,
    credentialCount,
    credentialInputError,
    invalidCredential,
    credentialValidation,
    structuredCredentials,
    hasVisibleModelErrors,
    t,
  } = options
  const channelStepState: ImportStepStates['channelStepState'] = visibleParamError
    ? 'error'
    : selectedChannel && !paramsError
      ? 'ready'
      : 'active'
  const channelStepSummary = (() => {
    if (visibleParamError) return visibleParamError
    if (!selectedChannel) return ''
    const channel =
      selectedChannel.channel_id === 'multi_protocol'
        ? `${t('import.presets.followClientProtocol')} (${selectedChannel.name})`
        : selectedChannel.name
    return t('import.steps.channel.summary', { channel })
  })()
  const credentialStepState: ImportStepStates['credentialStepState'] =
    invalidCredential || credentialValidation !== null
      ? 'error'
      : credentialCount > 0
        ? 'ready'
        : channelStepState === 'ready'
          ? 'active'
          : 'pending'
  const credentialStepSummary = (() => {
    if (invalidCredential) return t(`import.credentials.${credentialInputError}` as MessageId)
    if (credentialValidation) return t('import.steps.credentials.needsAttention')
    if (credentialCount > 0)
      return t(
        structuredCredentials
          ? 'import.steps.credentials.credentialCount'
          : 'import.steps.credentials.keyCount',
        { count: credentialCount },
      )
    return ''
  })()
  const modelStepSummary = (() => {
    if (hasVisibleModelErrors) return t('import.models.resolveErrors')
    if (draft.models.length) return t('import.models.count', { count: draft.models.length })
    if (paramsError) return t('import.steps.models.availableAfterChannel')
    if (credentialCount === 0) return t('import.steps.models.availableAfterCredentials')
    return t('import.steps.models.optionalSummary')
  })()
  return {
    channelStepState,
    channelStepSummary,
    credentialStepState,
    credentialStepTitle: t(
      structuredCredentials
        ? 'import.steps.credentials.structuredTitle'
        : 'import.steps.credentials.apiKeyTitle',
    ),
    credentialStepSummary,
    modelStepState: hasVisibleModelErrors ? 'error' : 'optional',
    modelStepSummary,
  }
}
