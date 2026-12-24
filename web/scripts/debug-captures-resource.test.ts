import assert from 'node:assert/strict'
import test from 'node:test'
import { QueryClient, QueryObserver } from '@tanstack/query-core'

import { ApiError } from '../src/shared/http/errors.ts'
import { createApiClient } from '../src/shared/http/client.ts'
import {
  debugCapturesQueryOptions,
  debugCapturesQueryPath,
  deriveDebugCaptureStatus,
  downloadDebugCapture,
  projectDebugCaptureList,
} from '../src/shared/control/resources/debug-captures.ts'

const requestID = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'
const captureID = '0123456789abcdef0123456789abcdef'
const instant = '2026-12-14T10:00:00.000Z'

function captureAttempt(overrides: Record<string, unknown> = {}) {
  return {
    id: '11111111111111111111111111111111',
    sequence: 7,
    metadata: { fields: { logical_attempt_id: `${requestID}:2` } },
    started_at: instant,
    state: 'completed',
    ...overrides,
  }
}

function captureSession(overrides: Record<string, unknown> = {}) {
  return {
    id: captureID,
    request_id: requestID,
    protocol: 'openai',
    operation: 'chat_completion',
    metadata: { request_id: requestID },
    created_at: instant,
    expires_at: instant,
    state: 'completed',
    attempts: [captureAttempt()],
    ...overrides,
  }
}

function projectedSession(overrides: Record<string, unknown> = {}) {
  return projectDebugCaptureList(captureList({ items: [captureSession(overrides)] }), {
    requestID,
    validAttemptSequences: [2],
  }).items[0]
}

function captureList(overrides: Record<string, unknown> = {}) {
  return {
    items: [captureSession()],
    offset: 0,
    limit: 50,
    more: false,
    ...overrides,
  }
}

void test('projects capture metadata without exposing raw content or inferring logical attempts', () => {
  const list = projectDebugCaptureList(
    captureList({
      items: [
        captureSession({
          attempts: [
            captureAttempt(),
            captureAttempt({
              id: '22222222222222222222222222222222',
              sequence: 8,
              metadata: { fields: {} },
            }),
          ],
        }),
      ],
    }),
    {
      requestID,
      validAttemptSequences: [2],
    },
  )

  assert.equal(list.items.length, 1)
  const [first, second] = list.items[0].attempts
  assert.equal(first.logical_attempt_ref, `${requestID}:2`)
  assert.equal(first.logical_attempt_sequence, 2)
  assert.equal(second.logical_attempt_ref, null)
  assert.equal(second.logical_attempt_sequence, null)
  assert.equal(list.items[0].created_at_ms, Date.parse(instant))
  assert.throws(() => projectDebugCaptureList(captureList({ secret: 'plaintext-secret' })))
})

void test('builds a bounded request-id capture query', () => {
  assert.equal(
    debugCapturesQueryPath(requestID),
    `/api/debug-captures?request_id=${requestID}&limit=50`,
  )
})

void test('only enables the capture query for an open log detail with a request id', () => {
  const client = createApiClient({
    fetch: async () => new Response('unexpected'),
    getAuthKey: () => 'test-key',
    getLocale: () => 'en-US',
    onUnauthorized: () => {},
  })
  const closed = debugCapturesQueryOptions(client, undefined, {})
  assert.equal(closed.enabled, false)
  assert.deepEqual(closed.queryKey, ['control', 'debug-captures', 'requests'])

  const open = debugCapturesQueryOptions(client, requestID, {})
  assert.equal(open.enabled, true)
  assert.deepEqual(open.queryKey, ['control', 'debug-captures', 'request', requestID])
})

void test('derives capture status without treating an empty result as eviction', () => {
  assert.equal(deriveDebugCaptureStatus({ sessions: [], unavailable: true }), 'unavailable')
  assert.equal(deriveDebugCaptureStatus({ sessions: [], captureEnabled: false }), 'disabled')
  assert.equal(deriveDebugCaptureStatus({ sessions: [], captureEnabled: true }), 'not_available')
  assert.equal(deriveDebugCaptureStatus({ sessions: [projectedSession()] }), 'downloadable')
  assert.equal(
    deriveDebugCaptureStatus({
      sessions: [projectedSession({ state: 'active' })],
    }),
    'capturing',
  )
  assert.equal(
    deriveDebugCaptureStatus({
      sessions: [projectedSession({ state: 'failed' })],
    }),
    'incomplete',
  )
})

void test('downloads the ZIP through the API client and surfaces expiry as an API error', async () => {
  const paths: string[] = []
  const client = createApiClient({
    fetch: async (input, init) => {
      paths.push(
        typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url,
      )
      assert.equal(new Headers(init?.headers).get('Authorization'), 'Bearer test-key')
      return new Response(new Blob(['zip-bytes']), { status: 200 })
    },
    getAuthKey: () => 'test-key',
    getLocale: () => 'en-US',
    onUnauthorized: () => {},
  })
  const archive = await downloadDebugCapture(client, captureID)
  assert.equal(await archive.text(), 'zip-bytes')
  assert.deepEqual(paths, [`/api/debug-captures/${captureID}/download`])

  const expired = createApiClient({
    fetch: async () =>
      new Response(JSON.stringify({ code: 'RESOURCE_NOT_FOUND', message: 'expired', data: null }), {
        status: 404,
        headers: { 'Content-Type': 'application/json' },
      }),
    getAuthKey: () => 'test-key',
    getLocale: () => 'en-US',
    onUnauthorized: () => {},
  })
  await assert.rejects(
    () => downloadDebugCapture(expired, captureID),
    (error: unknown) => error instanceof ApiError && error.status === 404,
  )
})

void test('handles the backend empty completed_at timestamp and retains session evidence without a logical link', () => {
  const list = projectDebugCaptureList(
    captureList({
      items: [
        captureSession({
          attempts: [
            captureAttempt({
              completed_at: '0001-01-01T00:00:00Z',
              metadata: { fields: { logical_attempt_id: `${requestID}:999` } },
            }),
          ],
        }),
      ],
    }),
    { requestID, validAttemptSequences: [2] },
  )
  assert.equal(list.items[0].attempts[0].completed_at_ms, null)
  assert.equal(list.items[0].attempts[0].link_state, 'unlinked')
  assert.equal(list.items[0].attempts[0].logical_attempt_sequence, null)
  assert.equal(deriveDebugCaptureStatus({ sessions: list.items }), 'downloadable')
})

void test('reprojects cached capture when log attempts arrive without another request', async () => {
  let requests = 0
  const client = createApiClient({
    fetch: async () => {
      requests++
      return new Response(JSON.stringify({ code: 0, message: '', data: captureList() }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    },
    getAuthKey: () => 'test-key',
    getLocale: () => 'en-US',
    onUnauthorized: () => {},
  })
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const observer = new QueryObserver(
    queryClient,
    debugCapturesQueryOptions(client, requestID, { validAttemptSequences: [] }),
  )
  const ready = new Promise<void>((resolve, reject) => {
    observer.subscribe((result) => {
      if (result.isError) reject(result.error)
      if (result.isSuccess) resolve()
    })
  })
  await ready
  assert.equal(observer.getCurrentResult().data?.items[0].attempts[0].link_state, 'unlinked')
  observer.setOptions(debugCapturesQueryOptions(client, requestID, { validAttemptSequences: [2] }))
  assert.equal(observer.getCurrentResult().data?.items[0].attempts[0].link_state, 'linked')
  assert.equal(requests, 1)
  observer.destroy()
  queryClient.clear()
})
