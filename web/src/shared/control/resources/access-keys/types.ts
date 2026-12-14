import type {
  AccessKeyCostLimitKind,
  AccessKeyDto,
  AccessKeyFiltersDto,
} from '@shared/control/types'

export interface CreateAccessKeyRequest {
  name: string
  status: AccessKeyDto['status']
  filters: AccessKeyFiltersDto
  expires_at_ms: number | null
  rpm_limit: number
  concurrency_limit: number

  cost_limit_rules: AccessKeyCostLimitRuleInput[]
}

export interface AccessKeyCostLimitRuleInput {
  id?: number
  kind: AccessKeyCostLimitKind
  limit_usd: string
  period_seconds?: number
}

export type UpdateAccessKeyRequest = Partial<{
  name: string
  status: AccessKeyDto['status']
  filters: AccessKeyFiltersDto
  expires_at_ms: number | null
  rpm_limit: number
  concurrency_limit: number

  cost_limit_rules: AccessKeyCostLimitRuleInput[]
}>
