import assert from 'node:assert/strict'
import test from 'node:test'
import type { ApiClient } from '../src/shared/http/client.ts'
import { listModelPrices } from '../src/shared/control/resources/model-prices.ts'

const row = {
  id: 1,
  channel_id: 'openai-compatible',
  channel_name: 'OpenAI Compatible',
  channel_mark: 'openai',
  channel_icon: 'openai',
  model_id: 'ux-model',
  prices: { input: '2.5', output: null, cache_read: null, cache_write: null },
  mode_schedules: {},
  pricing_status: 'configured',
  method: 'user_set',
  matched_provider_id: null,
  match_source: null,
  referenced: false,
  reference_count: 0,
  reference_group_count: 0,
  context_tiers: [],
  updated_at_ms: 1700000000000,
  can_reset: true,
  can_delete: true,
}

for (const search of ['', 'ux-model']) {
  void test(`model price list accepts backend pagination for search ${JSON.stringify(search)}`, async () => {
    let url = ''
    const items = search ? [row] : []
    const client = {
      request: async (path: string) => {
        url = path
        return {
          items,
          pagination: {
            page: 1,
            page_size: 20,
            total_items: items.length,
            total_pages: items.length,
          },
        }
      },
    } as unknown as ApiClient
    const result = await listModelPrices(client, {
      usage: 'all',
      status: 'all',
      search,
      page: 1,
      page_size: 20,
    })
    assert.equal(new URL(url, 'http://localhost').searchParams.get('search'), search || null)
    assert.equal(result.items.length, items.length)
    assert.equal(result.total_items, items.length)
    assert.equal(result.page, 1)
  })
}
