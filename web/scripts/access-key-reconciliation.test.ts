import assert from 'node:assert/strict'
import test from 'node:test'
import { findAccessKeyForReconciliation } from '@shared/domain/access-keys/access-key-edit-operation'
import type { ApiClient } from '@shared/http/client'

function collection(duplicate: boolean) {
  const pages: number[] = []
  const client: ApiClient = {
    async request<T>(path: string) {
      const page = Number(new URL(path, 'https://example.org').searchParams.get('page'))
      pages.push(page)
      const items = Array.from({ length: page === 3 ? 1 : 20 }, (_, index) => {
        const id = duplicate && page === 2 && index === 0 ? 1 : (page - 1) * 20 + index + 1
        return {
          id,
          name: `key ${id}`,
          masked_key: `sk-00000000****${String(id).padStart(4, '0')}`,
          status: 'active',
          filters: { groups: [], protocols: [], models: [], allowed_cidrs: [] },
          expires_at_ms: null,
          rpm_limit: 0,
          cost_limit_rules: [],
          created_at_ms: 1700000000000,
          updated_at_ms: 1700000000000,
          expired: false,
          last_request_at_ms: null,
        }
      })
      return {
        items,
        summary: { total: 41, active: 41, disabled: 0 },
        pagination: { page, page_size: 20, total_items: 41, total_pages: 3 },
      } as T
    },
  }
  return { client, pages }
}

void test('reconciliation validates the entire collection even after finding the target', async () => {
  const { client, pages } = collection(false)
  const key = await findAccessKeyForReconciliation(client, 1, new AbortController().signal)
  assert.equal(key?.id, 1)
  assert.deepEqual(pages, [1, 2, 3])
})

void test('a duplicate across pages stops reconciliation before requesting another page', async () => {
  const { client, pages } = collection(true)
  await assert.rejects(
    findAccessKeyForReconciliation(client, 1, new AbortController().signal),
    /ACCESS_KEY_COLLECTION_CHANGED_DURING_RECONCILIATION/,
  )
  assert.deepEqual(pages, [1, 2])
})
