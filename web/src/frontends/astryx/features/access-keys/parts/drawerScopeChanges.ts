import type {
  AccessKeyScopeDimension,
  AccessKeyScopeMode,
  GroupCatalogState,
} from '@shared/domain/access-keys/access-key-scope'

export function canChangeScopeValue(
  dimension: AccessKeyScopeDimension,
  value: number | string,
  adding: boolean,
  input: {
    formLocked: boolean
    scopeModes: Record<AccessKeyScopeDimension, AccessKeyScopeMode>
    groupCatalogState: GroupCatalogState
    baseGroups: readonly number[]
  },
): boolean {
  if (input.formLocked || input.scopeModes[dimension] !== 'restricted') {
    return false
  }
  if (dimension !== 'groups') {
    return input.groupCatalogState !== 'loading' && input.groupCatalogState !== 'error'
  }
  if (input.groupCatalogState === 'ready') return true
  if (input.groupCatalogState !== 'stale') return false
  if (!adding) return true
  return input.baseGroups.includes(value as number)
}

export function changedValues<T>(current: Iterable<T>, next: Iterable<T>): T[] {
  const currentSet = new Set(current)
  const nextSet = new Set(next)
  return [...nextSet].filter((value) => !currentSet.has(value))
}

export function withNormalizedModels(models: string[]): string[] {
  return models.map((model) => model.trim()).filter(Boolean)
}
