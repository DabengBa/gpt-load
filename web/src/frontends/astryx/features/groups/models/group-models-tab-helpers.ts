import { clientModel } from '@shared/domain/models/model-draft'
import type { ModelDraftItem } from '@shared/domain/groups/models/model-diff'
import { pagePath } from '@shared/routing/page-routes'

import { stringifySharedRouteSearch } from '../../../app/search-codec'
import { useUnsavedChanges } from '../../../app/use-unsaved-changes'

export function manualRow(key: number): ModelDraftItem {
  return {
    id: '',
    name: '',
    sources: [],
    alias: '',
    alias_enabled: false,
    weight: null,
    priority: null,
    pricing_status: 'pending',
    editable_id: true,
    key,
  }
}

// 调度跳转：带上对外模型/别名、来源分组与 entry 定位，让调度页精确高亮对应行；
// entry 标识缺失时仅带来源分组，由调度页在详情加载后按模型/别名解析首行。
export function scheduleHref(item: ModelDraftItem, groupId: number): string {
  const search: Record<string, string> = {
    schedule_model: clientModel(item) || item.name || item.id,
    schedule_group: String(groupId),
  }
  const entryID = item.entry_id?.trim()
  if (entryID) search.schedule_row = `${groupId}:${entryID}`
  return `${pagePath('schedule')}${stringifySharedRouteSearch(search)}`
}

export function useModelUnsavedChanges(
  dirty: boolean,
  operationBlocked: boolean,
  unified: boolean,
) {
  const { dialog } = useUnsavedChanges({
    dirty,
    blocked: operationBlocked,
    renderDialog: !unified,
    allowRouteUpdate: (current, next) => {
      const sameGroup =
        current.routeId === next.routeId && String(current.params.id) === String(next.params.id)
      if (!sameGroup) return false
      const nextTab = typeof next.search.tab === 'string' ? next.search.tab : undefined
      const currentTab = typeof current.search.tab === 'string' ? current.search.tab : undefined
      if (unified) return nextTab !== 'credentials'
      return nextTab === 'models' && currentTab === 'models'
    },
  })
  return dialog
}
