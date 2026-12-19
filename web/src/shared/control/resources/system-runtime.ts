import type { QueryFunctionContext } from '@tanstack/query-core'

import type { ApiClient } from '@shared/http/client'
import type { RequestLogHealthDto, RuntimeDebugCaptureHealthDto } from '@shared/control/types'
import { controlQueryKeys } from '@shared/control/query-keys'

import {
  assertNoSecretLikeFields,
  projectEpochMilliseconds,
  projectRecord,
  projectSafeInteger,
} from './projector'
import { projectDebugCaptureHealth, projectRequestLogHealth } from './health'

export interface SystemRuntimeGatewayDto {
  in_flight: number
  active_sse: number
  active_websocket: number
  upstream_calls_total: number
  upstream_retries_total: number
}

export interface SystemRuntimeQuotaDto {
  in_flight: number
  reserved_requests: number
  reserved_nano_usd: number
  concurrency_rejected_total: number
  budget_rejected_total: number
  overflow_fault_total: number
}

export interface SystemRuntimeSQLiteDto {
  wait_count: number
  wait_duration_ms: number
  max_open_connections: number
  in_use: number
}

export interface SystemRuntimeDto {
  observed_at_ms: number
  uptime_seconds: number
  blocked_access_keys_count: number
  gateway: SystemRuntimeGatewayDto
  access_quota: SystemRuntimeQuotaDto
  sqlite: SystemRuntimeSQLiteDto
  request_log: RequestLogHealthDto
  debug_capture: RuntimeDebugCaptureHealthDto
}

const runtimeFields = [
  'observed_at_ms',
  'uptime_seconds',
  'blocked_access_keys_count',
  'gateway',
  'access_quota',
  'sqlite',
  'request_log',
  'debug_capture',
] as const

const gatewayFields = [
  'in_flight',
  'active_sse',
  'active_websocket',
  'upstream_calls_total',
  'upstream_retries_total',
] as const

const quotaFields = [
  'in_flight',
  'reserved_requests',
  'reserved_nano_usd',
  'concurrency_rejected_total',
  'budget_rejected_total',
  'overflow_fault_total',
] as const

const sqliteFields = [
  'wait_count',
  'wait_duration_ms',
  'max_open_connections',
  'in_use',
] as const

function projectGateway(value: unknown): SystemRuntimeGatewayDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, gatewayFields)
  return {
    in_flight: projectSafeInteger(record.in_flight, { minimum: 0 }),
    active_sse: projectSafeInteger(record.active_sse, { minimum: 0 }),
    active_websocket: projectSafeInteger(record.active_websocket, { minimum: 0 }),
    upstream_calls_total: projectSafeInteger(record.upstream_calls_total, { minimum: 0 }),
    upstream_retries_total: projectSafeInteger(record.upstream_retries_total, { minimum: 0 }),
  }
}

function projectQuota(value: unknown): SystemRuntimeQuotaDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, quotaFields)
  return {
    in_flight: projectSafeInteger(record.in_flight, { minimum: 0 }),
    reserved_requests: projectSafeInteger(record.reserved_requests, { minimum: 0 }),
    reserved_nano_usd: projectSafeInteger(record.reserved_nano_usd, { minimum: 0 }),
    concurrency_rejected_total: projectSafeInteger(record.concurrency_rejected_total, {
      minimum: 0,
    }),
    budget_rejected_total: projectSafeInteger(record.budget_rejected_total, { minimum: 0 }),
    overflow_fault_total: projectSafeInteger(record.overflow_fault_total, { minimum: 0 }),
  }
}

function projectSQLite(value: unknown): SystemRuntimeSQLiteDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, sqliteFields)
  return {
    wait_count: projectSafeInteger(record.wait_count, { minimum: 0 }),
    wait_duration_ms: projectSafeInteger(record.wait_duration_ms, { minimum: 0 }),
    max_open_connections: projectSafeInteger(record.max_open_connections, { minimum: 0 }),
    in_use: projectSafeInteger(record.in_use, { minimum: 0 }),
  }
}

export function projectSystemRuntime(value: unknown): SystemRuntimeDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, runtimeFields)
  return {
    observed_at_ms: projectEpochMilliseconds(record.observed_at_ms),
    uptime_seconds: projectSafeInteger(record.uptime_seconds, { minimum: 0 }),
    blocked_access_keys_count: projectSafeInteger(record.blocked_access_keys_count, {
      minimum: 0,
    }),
    gateway: projectGateway(record.gateway),
    access_quota: projectQuota(record.access_quota),
    sqlite: projectSQLite(record.sqlite),
    request_log: projectRequestLogHealth(record.request_log),
    debug_capture: projectDebugCaptureHealth(record.debug_capture),
  }
}

async function getSystemRuntime(
  client: ApiClient,
  signal?: AbortSignal,
): Promise<SystemRuntimeDto> {
  return projectSystemRuntime(await client.request('/api/system/runtime', { signal }))
}

export function systemRuntimeQueryOptions(client: ApiClient) {
  return {
    queryKey: controlQueryKeys.systemRuntime(),
    queryFn: ({ signal }: QueryFunctionContext) => getSystemRuntime(client, signal),
    refetchOnWindowFocus: false,
  }
}
