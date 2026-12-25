import type { QueryFunctionContext } from '@tanstack/query-core'

import { controlQueryKeys } from '@shared/control/query-keys'
import type { ApiClientWithResponse } from '@shared/http/client'
import { InvalidResponseError } from '@shared/http/errors'

import {
  assertNoSecretLikeFields,
  projectArray,
  projectRecord,
  projectSafeInteger,
  projectString,
  projectBoolean,
} from './projector'
import { requestIDPattern } from './request-logs/validation'

const captureIDPattern = /^[0-9a-f]{32}$/
const captureStates = ['active', 'completed', 'failed', 'expired'] as const

const listFields = ['items', 'offset', 'limit', 'more'] as const
const sessionFields = [
  'id',
  'request_id',
  'access_key_id',
  'protocol',
  'operation',
  'metadata',
  'created_at',
  'expires_at',
  'state',
  'error',
  'attempts',
] as const
const attemptFields = [
  'id',
  'sequence',
  'metadata',
  'started_at',
  'completed_at',
  'state',
  'error',
] as const

type DebugCaptureState = (typeof captureStates)[number]
type DebugCaptureLinkState = 'linked' | 'unlinked'

interface DebugCaptureAttemptDto {
  capture_attempt_id: string
  storage_sequence: number
  state: string
  started_at_ms: number
  completed_at_ms: number | null
  logical_attempt_ref: string | null
  logical_attempt_sequence: number | null
  link_state: DebugCaptureLinkState
}

export interface DebugCaptureSessionDto {
  capture_id: string
  state: DebugCaptureState
  complete: boolean
  created_at_ms: number
  expires_at_ms: number
  protocol: string | null
  operation: string | null
  error_present: boolean
  attempts: DebugCaptureAttemptDto[]
}

export interface DebugCaptureListDto {
  items: DebugCaptureSessionDto[]
  offset: number
  limit: number
  more: boolean
}

export type DebugCaptureStatus =
  'downloadable' | 'capturing' | 'incomplete' | 'not_available' | 'unavailable' | 'disabled'

export interface DebugCaptureProjectionContext {
  requestID?: string
  validAttemptSequences?: readonly number[]
}

function toSequenceSet(sequences: readonly number[] | undefined): Set<number> {
  return new Set(sequences)
}

function projectTimestampMS(value: unknown): number {
  const parsed = Date.parse(projectString(value))
  if (!Number.isFinite(parsed)) throw new InvalidResponseError()
  return parsed
}

function projectOptionalString(value: unknown): string | null {
  if (value === undefined || value === null) return null
  return projectString(value, { allowEmpty: true })
}

function projectLogicalAttempt(
  fields: Record<string, unknown>,
  context: DebugCaptureProjectionContext,
): { ref: string; sequence: number } | null {
  const { requestID } = context
  if (requestID === undefined) return null
  const raw = fields.logical_attempt_id
  if (typeof raw !== 'string') return null
  const prefix = `${requestID}:`
  if (!raw.startsWith(prefix)) return null
  const parsed = Number(raw.slice(prefix.length))
  if (!Number.isSafeInteger(parsed) || parsed < 1) return null
  if (
    context.validAttemptSequences !== undefined &&
    !toSequenceSet(context.validAttemptSequences).has(parsed)
  ) {
    return null
  }
  return { ref: raw, sequence: parsed }
}

function projectDebugCaptureAttempt(
  value: unknown,
  context: DebugCaptureProjectionContext,
): DebugCaptureAttemptDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, attemptFields)
  const metadata = projectRecord(record.metadata)
  const fields = metadata.fields === undefined ? {} : projectRecord(metadata.fields)
  const logical = projectLogicalAttempt(fields, context)
  const completedAt = record.completed_at == null ? null : projectTimestampMS(record.completed_at)
  return {
    capture_attempt_id: projectString(record.id),
    storage_sequence: projectSafeInteger(record.sequence, { minimum: 0 }),
    state: projectString(record.state, { allowEmpty: true }),
    started_at_ms: projectTimestampMS(record.started_at),
    completed_at_ms: completedAt === -62135596800000 ? null : completedAt,
    logical_attempt_ref: logical?.ref ?? null,
    logical_attempt_sequence: logical?.sequence ?? null,
    link_state: logical === undefined || logical === null ? 'unlinked' : 'linked',
  }
}

function projectDebugCaptureSession(
  value: unknown,
  context: DebugCaptureProjectionContext,
): DebugCaptureSessionDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, sessionFields)
  const state = projectString(record.state)
  if (!captureStates.includes(state as DebugCaptureState)) throw new InvalidResponseError()
  return {
    capture_id: projectString(record.id),
    state: state as DebugCaptureState,
    complete: state === 'completed',
    created_at_ms: projectTimestampMS(record.created_at),
    expires_at_ms: projectTimestampMS(record.expires_at),
    protocol: projectOptionalString(record.protocol),
    operation: projectOptionalString(record.operation),
    error_present: projectOptionalString(record.error) !== null,
    attempts: projectArray(record.attempts, (attempt) =>
      projectDebugCaptureAttempt(attempt, context),
    ),
  }
}

export function projectDebugCaptureList(
  value: unknown,
  context: DebugCaptureProjectionContext = {},
): DebugCaptureListDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, listFields)
  return {
    items: projectArray(record.items, (item) => projectDebugCaptureSession(item, context)),
    offset: projectSafeInteger(record.offset, { minimum: 0 }),
    limit: projectSafeInteger(record.limit, { minimum: 1 }),
    more: projectBoolean(record.more),
  }
}

export function debugCapturesQueryPath(requestID: string): `/api/${string}` {
  if (!requestIDPattern.test(requestID)) throw new InvalidResponseError()
  return `/api/debug-captures?request_id=${requestID}&limit=50`
}

async function listDebugCaptures(
  client: ApiClientWithResponse,
  requestID: string | undefined,
  context: DebugCaptureProjectionContext,
  signal?: AbortSignal,
): Promise<DebugCaptureListDto> {
  if (requestID === undefined) throw new InvalidResponseError()
  const data = await client.request(debugCapturesQueryPath(requestID), { method: 'GET', signal })
  return projectDebugCaptureList(data, { ...context, requestID })
}

export function debugCapturesQueryOptions(
  client: ApiClientWithResponse,
  requestID: string | undefined,
  context: DebugCaptureProjectionContext = {},
  enabled: boolean = true,
) {
  const validAttemptSequencesSet = toSequenceSet(context.validAttemptSequences)
  return {
    queryKey:
      requestID === undefined
        ? controlQueryKeys.debugCaptures.requests()
        : controlQueryKeys.debugCaptures.request(requestID),
    queryFn: ({ signal }: QueryFunctionContext) => listDebugCaptures(client, requestID, {}, signal),
    select: (data: DebugCaptureListDto): DebugCaptureListDto => ({
      ...data,
      items: data.items.map((session) => ({
        ...session,
        attempts: session.attempts.map((attempt) => {
          const linked =
            attempt.logical_attempt_sequence !== null &&
            validAttemptSequencesSet.has(attempt.logical_attempt_sequence)
          return linked
            ? attempt
            : {
                ...attempt,
                logical_attempt_ref: null,
                logical_attempt_sequence: null,
                link_state: 'unlinked',
              }
        }),
      })),
    }),
    enabled: requestID !== undefined && enabled,
    gcTime: 0,
  }
}

export function deriveDebugCaptureStatus(options: {
  sessions: readonly DebugCaptureSessionDto[]
  captureEnabled?: boolean
  unavailable?: boolean
}): DebugCaptureStatus {
  const { sessions, captureEnabled, unavailable = false } = options
  if (unavailable) return 'unavailable'
  if (sessions.some((session) => session.complete)) return 'downloadable'
  if (sessions.some((session) => session.state === 'active')) return 'capturing'
  if (sessions.length > 0) return 'incomplete'
  if (captureEnabled === false) return 'disabled'
  return 'not_available'
}

export async function downloadDebugCapture(
  client: Pick<ApiClientWithResponse, 'requestBlob'>,
  captureID: string,
): Promise<Blob> {
  if (!captureIDPattern.test(captureID)) throw new InvalidResponseError()
  return client.requestBlob(`/api/debug-captures/${captureID}/download`)
}
