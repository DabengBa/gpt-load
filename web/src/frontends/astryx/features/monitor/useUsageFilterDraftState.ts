import { useState } from 'react'

import {
  createUsageFilterDraft,
  type UsageFilterDraft,
  type UsageFilterErrors,
} from '@shared/domain/monitor/usage-filters'
import type { UsageFilters } from '@shared/control/resources/usage'

export interface UsageFilterDraftState {
  signature: string
  draft: UsageFilterDraft
  errors: UsageFilterErrors
}

function usageFilterDraftSignature(filters: UsageFilters): string {
  return `${filters.range}|${filters.group_id ?? ''}|${filters.upstream_model ?? ''}|${filters.client_model ?? ''}`
}

export function useUsageFilterDraftState(
  appliedFilters: UsageFilters,
): [
  UsageFilterDraftState,
  (update: (prev: UsageFilterDraftState) => UsageFilterDraftState) => void,
] {
  const signature = usageFilterDraftSignature(appliedFilters)
  const [state, setState] = useState<UsageFilterDraftState>(() => ({
    signature,
    draft: createUsageFilterDraft(appliedFilters),
    errors: {},
  }))
  if (state.signature !== signature) {
    setState({
      signature,
      draft: createUsageFilterDraft(appliedFilters),
      errors: {},
    })
  }
  return [state, setState]
}
