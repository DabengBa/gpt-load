import assert from 'node:assert/strict'
import test from 'node:test'

import {
  buildLogsFilterHref,
  costIntegrityLogFilterPatch,
} from '../src/shared/routing/logs-route.ts'

void test('buildLogsFilterHref preserves admin scope and maps cost integrity kinds', () => {
  const href = buildLogsFilterHref({
    from_ms: 1000,
    to_ms: 2000,
    group_id: 7,
    channel_id: 'openai',
    upstream_model: 'gpt-4o',
    client_model: 'gpt-4o-alias',
    ...costIntegrityLogFilterPatch('unpriced'),
  })
  const url = new URL(href, 'http://localhost')
  assert.equal(url.pathname, '/logs')
  assert.equal(url.searchParams.get('from_ms'), '1000')
  assert.equal(url.searchParams.get('to_ms'), '2000')
  assert.equal(url.searchParams.get('group_id'), '7')
  assert.equal(url.searchParams.get('channel_id'), 'openai')
  assert.equal(url.searchParams.get('upstream_model'), 'gpt-4o')
  assert.equal(url.searchParams.get('client_model'), 'gpt-4o-alias')
  assert.equal(url.searchParams.get('cost_state'), 'unpriced')
})

void test('buildLogsFilterHref strips admin-only fields for access keys', () => {
  const href = buildLogsFilterHref(
    {
      from_ms: 1000,
      to_ms: 2000,
      group_id: 7,
      channel_id: 'openai',
      upstream_model: 'gpt-4o',
      client_model: 'gpt-4o-alias',
      ...costIntegrityLogFilterPatch('usage_missing'),
    },
    true,
  )
  const url = new URL(href, 'http://localhost')
  assert.equal(url.pathname, '/logs')
  assert.equal(url.searchParams.get('group_id'), null)
  assert.equal(url.searchParams.get('channel_id'), null)
  assert.equal(url.searchParams.get('upstream_model'), null)
  assert.equal(url.searchParams.get('client_model'), 'gpt-4o-alias')
  assert.equal(url.searchParams.get('usage_state'), 'missing')
})

void test('costIntegrityLogFilterPatch maps partial pricing and partial usage', () => {
  assert.deepEqual(costIntegrityLogFilterPatch('pricing_partial'), {
    pricing_completeness: 'partial',
  })
  assert.deepEqual(costIntegrityLogFilterPatch('usage_partial'), {
    usage_state: 'partial',
  })
})
