import type { AccessProtocol, ReasoningEffortDto } from '@shared/control/types'
import type {
  RouteInspectCredentialDto,
  RouteInspectOperation,
  RouteInspectReasonCode,
  RouteInspectRequirement,
} from '@shared/control/resources/route-inspection'

export interface ModelRouteScheduleIndexItemDto {
  external_model: string
  protocol: AccessProtocol
  operation: RouteInspectOperation
  candidate_count: number
  group_count: number
  cooled_candidates: number
  blacklisted_candidates: number
}

export interface ModelRouteScheduleIndexDto {
  items: ModelRouteScheduleIndexItemDto[]
}

type ModelRouteScheduleRuntimeState = 'available' | 'blacklisted' | 'cooldown'
type ModelRouteScheduleBreakerSource = 'default' | 'entry'
type ModelRouteScheduleRecoveryPhase = 0 | 1 | 2 | 3 | 4

export interface ModelRouteScheduleBreakerParametersDto {
  blacklist_threshold: number | null
  cooldown_seconds: number | null
}

interface ModelRouteScheduleBreakerSourcesDto {
  blacklist_threshold: ModelRouteScheduleBreakerSource
  cooldown_seconds: ModelRouteScheduleBreakerSource
}

export interface ModelRouteScheduleBreakerDto {
  configured: ModelRouteScheduleBreakerParametersDto
  effective: ModelRouteScheduleBreakerParametersDto
  sources: ModelRouteScheduleBreakerSourcesDto
}

export interface ModelRouteScheduleRuntimeDto {
  state: ModelRouteScheduleRuntimeState
  cooldown_until_ms: number | null
  blacklist_release_at_ms: number | null
  failure_count: number
  failure_version: number
}

type ModelRouteScheduleReasoningSource = 'entry' | 'client' | 'provider_default'

export interface ModelRouteScheduleReasoningDto {
  configured: ReasoningEffortDto | null
  effective: ReasoningEffortDto | null
  source: ModelRouteScheduleReasoningSource
}

export interface ModelRouteScheduleEntryDto {
  entry_id: string
  concurrency_limit: number
  effective_concurrency_limit: number
  model_id: string
  alias: string
  weight: number
  effective_weight: number
  priority: number
  enabled: boolean
  circuit_breaker: ModelRouteScheduleBreakerDto
  reasoning: ModelRouteScheduleReasoningDto
  runtime: ModelRouteScheduleRuntimeDto
  included: boolean
  routable: boolean
  reason_code: RouteInspectReasonCode | null
  configured_share: number
  effective_share: number
  recovery_state: ModelRouteScheduleRecoveryPhase
  recovery_cycle: number
  recovery_occupancy: number
  credentials: RouteInspectCredentialDto[]
}

export interface ModelRouteScheduleGroupDto {
  group_id: number
  group_name: string
  channel_id: string
  enabled: boolean
  request_count: number
  success_rate: number
  entries: ModelRouteScheduleEntryDto[]
}

export interface ModelRouteScheduleDetailRequest {
  protocol: AccessProtocol
  external_model: string
  operation?: RouteInspectOperation
}

export interface ModelRouteScheduleDetailDto {
  observed_at_ms: number
  snapshot_revision: number
  external_model: string | null
  protocol: AccessProtocol
  operation: RouteInspectOperation
  route_requirement: RouteInspectRequirement
  routable: boolean
  reason_code: RouteInspectReasonCode | null
  groups: ModelRouteScheduleGroupDto[]
}

interface ModelRouteScheduleBreakerPatch {
  blacklist_threshold?: number | null
  cooldown_seconds?: number | null
}

export interface ModelRouteSchedulePatchUpdate {
  group_id: number
  concurrency_limit?: number
  entry_id: string
  weight?: number | null
  priority?: number | null
  enabled?: boolean
  circuit_breaker?: ModelRouteScheduleBreakerPatch | null
  reasoning_effort?: ReasoningEffortDto | null
}

export interface ModelRouteSchedulePatchRequest {
  snapshot_revision: number
  protocol?: AccessProtocol
  external_model?: string
  operation?: RouteInspectOperation
  updates: ModelRouteSchedulePatchUpdate[]
}

export interface ModelRouteSchedulePatchResponse {
  snapshot_revision_new: number
  detail: ModelRouteScheduleDetailDto | null
}

export interface ModelRouteScheduleRecoverRequest {
  group_id: number
  entry_id: string
  failure_version: number
}

export interface ModelRouteScheduleRecoverResponse {
  group_id: number
  entry_id: string
  runtime: ModelRouteScheduleRuntimeDto
}

export const modelRouteScheduleRevisionConflictCode = 'MODEL_ROUTE_SCHEDULE_REVISION_CONFLICT'
