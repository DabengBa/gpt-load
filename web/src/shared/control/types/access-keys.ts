import type { AccessProtocol } from '../types'

export interface AccessKeyFiltersDto {
  groups: number[]
  protocols: AccessProtocol[]
  models: string[]
  allowed_cidrs: string[]
}

export type AccessKeyCostLimitKind = 'total' | 'periodic'
type AccessKeyCostLimitRuleState = 'available' | 'inactive' | 'exhausted'

export interface AccessKeyCostLimitRuleDto {
  id: number
  kind: AccessKeyCostLimitKind
  limit_usd: string
  period_seconds: number
}

export interface AccessKeyCostLimitRuleStatusDto extends AccessKeyCostLimitRuleDto {
  used_usd: string
  reserved_usd: string
  remaining_usd: string
  status: AccessKeyCostLimitRuleState
  window_started_at_ms: number | null
  window_ends_at_ms: number | null
}

export interface AccessKeyCostLimitStatusDto {
  observed_at_ms: number
  allowed: boolean
  recoverable: boolean
  next_available_at_ms: number | null
  rules: AccessKeyCostLimitRuleStatusDto[]
}

export interface HealthAccessKeyCostLimitDto {
  access_key_id: number
  name: string
  masked_key: string
  recoverable: boolean
  next_available_at_ms: number | null
  blocking_rules: AccessKeyCostLimitRuleStatusDto[]
}

export interface AccessKeyDto {
  id: number
  name: string
  masked_key: string
  status: 'active' | 'disabled'
  filters: AccessKeyFiltersDto
  expires_at_ms: number | null
  rpm_limit: number
  concurrency_limit: number
  cost_limit_rules: AccessKeyCostLimitRuleDto[]
  cost_limit_status: AccessKeyCostLimitStatusDto | null
  created_at_ms: number
  updated_at_ms: number
}

export type AccessKeyCollectionStatus = AccessKeyDto['status']

export interface AccessKeyCollectionFilters {
  q?: string
  status?: AccessKeyCollectionStatus
  page: number
  page_size: 20
}

export interface AccessKeyCollectionSummaryDto {
  total: number
  active: number
  disabled: number
}

export interface AccessKeyCollectionItemDto extends AccessKeyDto {
  expired: boolean
  last_request_at_ms: number | null
}

export interface AccessKeyCollectionPaginationDto {
  page: number
  page_size: 20
  total_items: number
  total_pages: number
}

export interface AccessKeyCollectionResponseDto {
  summary: AccessKeyCollectionSummaryDto
  items: AccessKeyCollectionItemDto[]
  pagination: AccessKeyCollectionPaginationDto
}

export interface AccessKeyOptionDto {
  id: number
  name: string
  status: AccessKeyDto['status']
}

export interface AccessKeyCreateResultDto extends AccessKeyDto {
  key?: string
  replayed: boolean
}

export interface AccessKeyRotateResultDto extends AccessKeyDto {
  key?: string
  replayed: boolean
}

export interface AccessKeyRevealDto {
  id: number
  key: string
  revealed_at_ms: number
}

export type AgentCredentialScope =
  'diagnostics:read' | 'changes:propose' | 'changes:apply' | 'routes:write'

export interface AgentCredentialDto {
  id: number
  name: string
  scopes: AgentCredentialScope[]
  status: 'active' | 'disabled'
  expires_at_ms: number | null
  disabled_at_ms: number | null
  created_at_ms: number
  updated_at_ms: number
}

export interface AgentCredentialListDto {
  items: AgentCredentialDto[]
}

export interface AgentCredentialCreateResultDto extends AgentCredentialDto {
  secret?: string
  replayed: boolean
  operation_id: string
}
