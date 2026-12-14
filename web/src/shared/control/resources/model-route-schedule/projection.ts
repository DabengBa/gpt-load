import type {
  RouteInspectCredentialDto,
  RouteInspectReasonCode,
} from '@shared/control/resources/route-inspection'
import type {
  ModelRouteScheduleBreakerDto,
  ModelRouteScheduleBreakerParametersDto,
  ModelRouteScheduleDetailDto,
  ModelRouteScheduleEntryDto,
  ModelRouteScheduleGroupDto,
  ModelRouteScheduleIndexDto,
  ModelRouteSchedulePatchResponse,
  ModelRouteScheduleReasoningDto,
  ModelRouteScheduleRecoverResponse,
  ModelRouteScheduleRuntimeDto,
} from './types'
import type { ReasoningEffortDto } from '@shared/control/types'
import { InvalidResponseError } from '@shared/http/errors'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEnum,
  projectEpochMilliseconds,
  projectFiniteNumber,
  projectNullableEpochMilliseconds,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import {
  routeInspectOperations,
  routeInspectReasonCodes,
  routeInspectRequirements,
} from '@shared/control/resources/route-inspection'
import { enabledDataProtocols } from '@shared/control/protocols'

const indexFields = [
  'external_model',
  'protocol',
  'operation',
  'candidate_count',
  'group_count',
  'cooled_candidates',
  'blacklisted_candidates',
] as const
const detailFields = [
  'observed_at_ms',
  'snapshot_revision',
  'external_model',
  'protocol',
  'operation',
  'route_requirement',
  'access_key',
  'routable',
  'reason_code',
  'groups',
] as const
const groupFields = [
  'group_id',
  'group_name',
  'channel_id',
  'enabled',
  'request_count',
  'success_rate',
  'entries',
] as const
const entryFields = [
  'entry_id',
  'concurrency_limit',
  'effective_concurrency_limit',
  'model_id',
  'alias',
  'weight',
  'effective_weight',
  'priority',
  'enabled',
  'circuit_breaker',
  'reasoning',
  'runtime',
  'included',
  'routable',
  'reason_code',
  'configured_share',
  'effective_share',
  'recovery_state',
  'recovery_cycle',
  'recovery_occupancy',
  'credentials',
] as const
const credentialFields = ['credential_id', 'available', 'reason_code', 'cooldown_until_ms'] as const
const breakerFields = ['configured', 'effective', 'sources'] as const
const breakerParameterFields = ['blacklist_threshold', 'cooldown_seconds'] as const
const breakerSourceFields = ['blacklist_threshold', 'cooldown_seconds'] as const
const runtimeFields = [
  'state',
  'cooldown_until_ms',
  'blacklist_release_at_ms',
  'failure_count',
  'failure_version',
] as const
const runtimeStates = ['available', 'blacklisted', 'cooldown'] as const
const recoveryPhases = [0, 1, 2, 3, 4] as const
const breakerSources = ['default', 'entry'] as const
export const reasoningEffortValues = [
  'none',
  'minimal',
  'low',
  'medium',
  'high',
  'xhigh',
  'max',
] as const
const reasoningSources = ['entry', 'client', 'provider_default'] as const
const reasoningFields = ['configured', 'effective', 'source'] as const

function invalidResponse(): never {
  throw new InvalidResponseError()
}

function projectNonBlankString(value: unknown): string {
  const result = projectString(value)
  if (result !== result.trim()) invalidResponse()
  return result
}

function projectNullableNonBlankString(value: unknown): string | null {
  return value === null ? null : projectNonBlankString(value)
}

function projectReason(value: unknown): RouteInspectReasonCode | null {
  return value === null ? null : projectEnum(value, routeInspectReasonCodes)
}

function projectCredential(value: unknown): RouteInspectCredentialDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, credentialFields)
  return {
    credential_id: projectSafeInteger(record.credential_id, { minimum: 1 }),
    available: projectBoolean(record.available),
    reason_code: projectReason(record.reason_code),
    cooldown_until_ms: projectNullableEpochMilliseconds(record.cooldown_until_ms),
  }
}

function projectBreakerParameters(value: unknown): ModelRouteScheduleBreakerParametersDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, breakerParameterFields)
  return {
    blacklist_threshold:
      record.blacklist_threshold === null
        ? null
        : projectSafeInteger(record.blacklist_threshold, { minimum: 1 }),
    cooldown_seconds:
      record.cooldown_seconds === null
        ? null
        : projectSafeInteger(record.cooldown_seconds, { minimum: 0 }),
  }
}

function projectBreaker(value: unknown): ModelRouteScheduleBreakerDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, breakerFields)
  const configured = projectBreakerParameters(record.configured)
  const effective = projectBreakerParameters(record.effective)
  const sourcesRecord = projectRecord(record.sources)
  assertNoSecretLikeFields(sourcesRecord, breakerSourceFields)
  const sources = {
    blacklist_threshold: projectEnum(sourcesRecord.blacklist_threshold, breakerSources),
    cooldown_seconds: projectEnum(sourcesRecord.cooldown_seconds, breakerSources),
  }

  for (const parameter of ['blacklist_threshold', 'cooldown_seconds'] as const) {
    if (
      (sources[parameter] === 'entry' &&
        (configured[parameter] === null || configured[parameter] !== effective[parameter])) ||
      (sources[parameter] === 'default' && configured[parameter] !== null)
    ) {
      invalidResponse()
    }
  }
  return { configured, effective, sources }
}

function projectRuntime(value: unknown, observedAtMS?: number): ModelRouteScheduleRuntimeDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, runtimeFields)
  const cooldownUntilMS = projectNullableEpochMilliseconds(record.cooldown_until_ms)
  const blacklistReleaseAtMS = projectNullableEpochMilliseconds(record.blacklist_release_at_ms)
  if (observedAtMS !== undefined && cooldownUntilMS !== null && cooldownUntilMS <= observedAtMS) {
    invalidResponse()
  }
  return {
    state: projectEnum(record.state, runtimeStates),
    cooldown_until_ms: cooldownUntilMS,
    blacklist_release_at_ms: blacklistReleaseAtMS,
    failure_count: projectSafeInteger(record.failure_count, { minimum: 0 }),
    failure_version: projectSafeInteger(record.failure_version, { minimum: 0 }),
  }
}

function projectNullableReasoningEffort(value: unknown): ReasoningEffortDto | null {
  return value === null ? null : projectEnum(value, reasoningEffortValues)
}

export function isReasoningEffort(value: string): value is ReasoningEffortDto {
  return reasoningEffortValues.some((effort) => effort === value)
}

function projectReasoning(value: unknown): ModelRouteScheduleReasoningDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, reasoningFields)

  const configured = projectNullableReasoningEffort(record.configured)
  const effective = projectNullableReasoningEffort(record.effective)
  const source = projectEnum(record.source, reasoningSources)
  if (
    (source === 'entry' && (configured === null || configured !== effective)) ||
    ((source === 'client' || source === 'provider_default') && configured !== null)
  ) {
    invalidResponse()
  }
  return { configured, effective, source }
}

function projectEntry(value: unknown, observedAtMS: number): ModelRouteScheduleEntryDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, entryFields)
  const priority = projectSafeInteger(record.priority, { minimum: 1 })
  return {
    entry_id: projectNonBlankString(record.entry_id),
    concurrency_limit: projectSafeInteger(record.concurrency_limit, {
      minimum: 0,
      maximum: 2147483647,
    }),
    effective_concurrency_limit: projectSafeInteger(record.effective_concurrency_limit, {
      minimum: 0,
      maximum: 2147483647,
    }),
    model_id: projectNonBlankString(record.model_id),
    alias: projectString(record.alias, { allowEmpty: true }),
    weight: projectSafeInteger(record.weight, { minimum: 0, maximum: 100 }),
    effective_weight: projectSafeInteger(record.effective_weight, { minimum: 0, maximum: 100 }),
    priority,
    enabled: projectBoolean(record.enabled),
    circuit_breaker: projectBreaker(record.circuit_breaker),
    reasoning: projectReasoning(record.reasoning),
    runtime: projectRuntime(record.runtime, observedAtMS),
    included: projectBoolean(record.included),
    routable: projectBoolean(record.routable),
    reason_code: projectReason(record.reason_code),
    configured_share: projectFiniteNumber(record.configured_share, { minimum: 0, maximum: 1 }),
    effective_share: projectFiniteNumber(record.effective_share, { minimum: 0, maximum: 1 }),
    recovery_state: projectEnum(record.recovery_state, recoveryPhases),
    recovery_cycle: projectSafeInteger(record.recovery_cycle, { minimum: 0 }),
    recovery_occupancy: projectSafeInteger(record.recovery_occupancy, {
      minimum: 0,
      maximum: 2147483647,
    }),
    credentials: projectArray(record.credentials, projectCredential),
  }
}

function projectGroup(value: unknown, observedAtMS: number): ModelRouteScheduleGroupDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupFields)
  const requestCount = projectSafeInteger(record.request_count, { minimum: 0 })
  const successRate = projectFiniteNumber(record.success_rate, { minimum: 0, maximum: 1 })
  if (requestCount === 0 && successRate !== 0) invalidResponse()
  return {
    group_id: projectSafeInteger(record.group_id, { minimum: 1 }),
    group_name: projectNonBlankString(record.group_name),
    channel_id: projectNonBlankString(record.channel_id),
    enabled: projectBoolean(record.enabled),
    request_count: requestCount,
    success_rate: successRate,
    entries: projectArray(record.entries, (entry) => projectEntry(entry, observedAtMS)),
  }
}

export function projectModelRouteScheduleIndex(value: unknown): ModelRouteScheduleIndexDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['items'])
  const items = projectArray(record.items, (item) => {
    const itemRecord = projectRecord(item)
    assertNoSecretLikeFields(itemRecord, indexFields)
    const result = {
      external_model: projectNonBlankString(itemRecord.external_model),
      protocol: projectEnum(itemRecord.protocol, enabledDataProtocols),
      operation: projectEnum(itemRecord.operation, routeInspectOperations),
      candidate_count: projectSafeInteger(itemRecord.candidate_count, { minimum: 0 }),
      group_count: projectSafeInteger(itemRecord.group_count, { minimum: 0 }),
      cooled_candidates: projectSafeInteger(itemRecord.cooled_candidates, { minimum: 0 }),
      blacklisted_candidates: projectSafeInteger(itemRecord.blacklisted_candidates, { minimum: 0 }),
    }
    if (
      result.group_count > result.candidate_count ||
      result.cooled_candidates + result.blacklisted_candidates > result.candidate_count
    ) {
      invalidResponse()
    }
    return result
  })
  if (
    new Set(items.map(({ external_model: externalModel }) => externalModel)).size !== items.length
  ) {
    invalidResponse()
  }
  return { items }
}

export function projectModelRouteScheduleDetail(value: unknown): ModelRouteScheduleDetailDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, detailFields)
  const observedAtMS = projectEpochMilliseconds(record.observed_at_ms)
  const groups = projectArray(record.groups, (group) => projectGroup(group, observedAtMS))
  const configuredSharesByPriority = new Map<number, number>()
  for (const group of groups) {
    for (const entry of group.entries) {
      configuredSharesByPriority.set(
        entry.priority,
        (configuredSharesByPriority.get(entry.priority) ?? 0) + entry.configured_share,
      )
    }
  }
  for (const total of configuredSharesByPriority.values()) {
    if (total > 0 && Math.abs(total - 1) > 1e-9) invalidResponse()
  }

  const positiveShares = groups.flatMap(({ entries }) =>
    entries.map(({ effective_share: share }) => share).filter((share) => share > 0),
  )
  const shareTotal = positiveShares.reduce((total, share) => total + share, 0)
  if (positiveShares.length > 0 && Math.abs(shareTotal - 1) > 1e-9) invalidResponse()
  const entryKeys = groups.flatMap(({ group_id: groupID, entries }) =>
    entries.map(({ entry_id: entryID }) => `${groupID}\u0000${entryID}`),
  )
  if (new Set(entryKeys).size !== entryKeys.length) invalidResponse()
  return {
    observed_at_ms: observedAtMS,
    snapshot_revision: projectSafeInteger(record.snapshot_revision, { minimum: 1 }),
    external_model: projectNullableNonBlankString(record.external_model),
    protocol: projectEnum(record.protocol, enabledDataProtocols),
    operation: projectEnum(record.operation, routeInspectOperations),
    route_requirement: projectEnum(record.route_requirement, routeInspectRequirements),
    routable: projectBoolean(record.routable),
    reason_code: projectReason(record.reason_code),
    groups,
  }
}

export function projectPatchResponse(value: unknown): ModelRouteSchedulePatchResponse {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['snapshot_revision_new', 'detail'])
  const snapshotRevisionNew = projectSafeInteger(record.snapshot_revision_new, { minimum: 1 })
  const detail = record.detail === null ? null : projectModelRouteScheduleDetail(record.detail)
  if (detail !== null && detail.snapshot_revision !== snapshotRevisionNew) invalidResponse()
  return { snapshot_revision_new: snapshotRevisionNew, detail }
}

export function projectRecoverResponse(value: unknown): ModelRouteScheduleRecoverResponse {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['group_id', 'entry_id', 'runtime'])
  const runtime = projectRuntime(record.runtime)
  if (
    runtime.state !== 'available' ||
    runtime.cooldown_until_ms !== null ||
    runtime.failure_count !== 0
  ) {
    invalidResponse()
  }
  return {
    group_id: projectSafeInteger(record.group_id, { minimum: 1 }),
    entry_id: projectNonBlankString(record.entry_id),
    runtime,
  }
}
