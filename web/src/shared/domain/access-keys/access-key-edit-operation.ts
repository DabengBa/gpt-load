import type { ApiClient } from '@shared/http/client'
import type { AccessKeyDto } from '@shared/control/types'
import {
  listAccessKeyCollection,
  type UpdateAccessKeyRequest,
} from '@shared/control/resources/access-keys'

export interface PendingAccessKeyEditOperation {
  base: AccessKeyDto
  patch: UpdateAccessKeyRequest
  state: 'indeterminate' | 'reconciling'
}

export async function findAccessKeyForReconciliation(
  client: ApiClient,
  id: number,
  signal: AbortSignal,
): Promise<AccessKeyDto | undefined> {
  const firstPage = await listAccessKeyCollection(client, { page: 1, page_size: 20 }, signal)
  const expectedSummary = firstPage.summary
  const expectedPagination = firstPage.pagination
  const seen = new Set<number>()
  let target: AccessKeyDto | undefined

  function capturePage(page: typeof firstPage): void {
    if (
      page.summary.total !== expectedSummary.total ||
      page.summary.active !== expectedSummary.active ||
      page.summary.disabled !== expectedSummary.disabled ||
      page.pagination.total_items !== expectedPagination.total_items ||
      page.pagination.total_pages !== expectedPagination.total_pages ||
      page.pagination.page_size !== expectedPagination.page_size
    ) {
      throw new Error('ACCESS_KEY_COLLECTION_CHANGED_DURING_RECONCILIATION')
    }
    for (const accessKey of page.items) {
      if (seen.has(accessKey.id)) {
        throw new Error('ACCESS_KEY_COLLECTION_CHANGED_DURING_RECONCILIATION')
      }
      seen.add(accessKey.id)
      if (accessKey.id === id) target = accessKey
    }
  }

  // Pull one page at a time. A failed consistency check must stop further requests.
  function captureRemainingPages(page: number): Promise<void> {
    if (page > expectedPagination.total_pages) return Promise.resolve()
    return listAccessKeyCollection(client, { page, page_size: 20 }, signal).then((result) => {
      capturePage(result)
      return captureRemainingPages(page + 1)
    })
  }

  capturePage(firstPage)
  await captureRemainingPages(2)
  if (seen.size !== expectedPagination.total_items) {
    throw new Error('ACCESS_KEY_COLLECTION_CHANGED_DURING_RECONCILIATION')
  }
  return target
}
