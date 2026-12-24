// Model discovery may return a base URL suggestion after the original target was
// exhausted with an empty model list (`internal/control/discover.go`
// ModelDiscoveryResult.BaseURLSuggestion). The web projection must expose it as
// `base_url_suggestion` and reject anything unexpected.
import assert from 'node:assert/strict'
import test from 'node:test'

import { createApiClient } from '../src/shared/http/client.ts'
import { discoverModels } from '../src/shared/control/resources/groups.ts'
import { classifyBaseURLSuggestion } from '../src/shared/lib/upstream-base-url.ts'

function clientReturning(data: unknown) {
  const requests: Array<{ path: string; body: unknown; method: string | undefined }> = []
  const client = createApiClient({
    fetch: async (input, init) => {
      requests.push({
        path:
          typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url,
        body: typeof init?.body === 'string' ? JSON.parse(init.body) : null,
        method: init?.method,
      })
      return new Response(JSON.stringify({ code: 0, message: 'ok', data }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    },
    getAuthKey: () => 'test-key',
    getLocale: () => 'en-US',
    onUnauthorized: () => {},
  })
  return { client, requests }
}

const request = { channel_id: 'openai_compatible', params: { base_url: 'https://example.com/v1' } }

void test('discovery result without a suggestion keeps working', async () => {
  const { client, requests } = clientReturning({
    models: [
      {
        id: 'gpt-4o',
        name: 'gpt-4o',
        sources: ['live'],
        pricing_status: 'pending',
        pricing_source: null,
      },
    ],
  })
  const result = await discoverModels(client, request)
  assert.equal(requests[0]?.path, '/api/models/discover')
  assert.deepEqual(result.base_url_suggestion, undefined)
  assert.equal(result.models.length, 1)
})

void test('discovery result exposes the suggested base URL and status', async () => {
  const { client } = clientReturning({
    models: [],
    base_url_suggestion: { base_url: 'https://example.com/v1', status_code: 200 },
  })
  const result = await discoverModels(client, request)
  assert.deepEqual(result.base_url_suggestion, {
    base_url: 'https://example.com/v1',
    status_code: 200,
  })
})

void test('a 401/403 suggestion still projects as unverified', async () => {
  for (const status of [401, 403]) {
    const { client } = clientReturning({
      models: [],
      base_url_suggestion: { base_url: 'https://example.com', status_code: status },
    })
    const result = await discoverModels(client, request)
    assert.equal(result.base_url_suggestion?.status_code, status)
  }
})

void test('suggestion with an unknown field is rejected', async () => {
  const { client } = clientReturning({
    models: [],
    base_url_suggestion: { base_url: 'https://example.com', status_code: 200, api_key: 'sk-live' },
  })
  await assert.rejects(() => discoverModels(client, request))
})

void test('suggestion with an invalid base URL is rejected', async () => {
  for (const base_url of ['', 'not a url', 'ftp://example.com', ' https://example.com']) {
    const { client } = clientReturning({
      models: [],
      base_url_suggestion: { base_url, status_code: 200 },
    })
    await assert.rejects(() => discoverModels(client, request))
  }
})

void test('suggestion with an out-of-range status is rejected', async () => {
  for (const status_code of [0, 99, 600, 200.5]) {
    const { client } = clientReturning({
      models: [],
      base_url_suggestion: { base_url: 'https://example.com', status_code },
    })
    await assert.rejects(() => discoverModels(client, request))
  }
})

void test('a 200 suggestion is verified because the model list parsed', () => {
  assert.equal(classifyBaseURLSuggestion(200), 'verified')
})

void test('401 and 403 suggestions are unverified: the URL exists but auth failed', () => {
  assert.equal(classifyBaseURLSuggestion(401), 'unverified')
  assert.equal(classifyBaseURLSuggestion(403), 'unverified')
})

void test('other suggestion statuses are unknown', () => {
  for (const status of [201, 301, 404, 500, 599]) {
    assert.equal(classifyBaseURLSuggestion(status), 'unknown', `status ${status}`)
  }
})
