import { useNavigate } from '@tanstack/react-router'
import { useState } from 'react'

import type { GroupCollectionItemDto } from '@shared/control/types'
import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import {
  cacheGroupSettings,
  copyGroup,
  invalidateGroupSettingsDependents,
  updateGroupSettings,
} from '@shared/control/resources/groups'
import { createUUID } from '@shared/lib/uuid'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { groupDetailHref } from './group-detail-href'

type MutationDeps = {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  queryClient: ReturnType<typeof useAppServices>['queryClient']
  toast: ReturnType<typeof useAppServices>['toast']
  t: ReturnType<typeof useT>
  navigate: ReturnType<typeof useNavigate>
  setOptimisticEnabled: (
    update: (prev: ReadonlyMap<number, boolean>) => ReadonlyMap<number, boolean>,
  ) => void
  setTogglingGroupIDs: (update: (prev: ReadonlySet<number>) => ReadonlySet<number>) => void
  setCopyingGroupIDs: (update: (prev: ReadonlySet<number>) => ReadonlySet<number>) => void
}

type MutationState = {
  togglingGroupIDs: ReadonlySet<number>
  copyingGroupIDs: ReadonlySet<number>
  optimisticEnabled: ReadonlyMap<number, boolean>
}

function useMutationDeps(): MutationDeps & MutationState {
  const t = useT()
  const navigate = useNavigate()
  const { apiClient, queryClient, toast } = useAppServices()
  const [togglingGroupIDs, setTogglingGroupIDs] = useState<ReadonlySet<number>>(new Set())
  const [copyingGroupIDs, setCopyingGroupIDs] = useState<ReadonlySet<number>>(new Set())
  const [optimisticEnabled, setOptimisticEnabled] = useState<ReadonlyMap<number, boolean>>(
    new Map(),
  )
  return {
    apiClient,
    queryClient,
    toast,
    t,
    navigate,
    setOptimisticEnabled,
    setTogglingGroupIDs,
    setCopyingGroupIDs,
    togglingGroupIDs,
    copyingGroupIDs,
    optimisticEnabled,
  }
}

async function runToggle(
  deps: MutationDeps,
  group: GroupCollectionItemDto,
  next: boolean,
): Promise<void> {
  const { apiClient, queryClient, toast, t, setOptimisticEnabled, setTogglingGroupIDs } = deps
  setOptimisticEnabled((prev) => new Map(prev).set(group.id, next))
  setTogglingGroupIDs((prev) => new Set(prev).add(group.id))
  try {
    const settings = await updateGroupSettings(apiClient, group.id, { enabled: next })
    cacheGroupSettings(queryClient, group.id, settings)
    await invalidateGroupSettingsDependents(queryClient, group.id)
    toast.show({
      message: t(next ? 'groups.collection.enabledOn' : 'groups.collection.enabledOff', {
        name: group.name,
      }),
      tone: next ? 'success' : 'warning',
    })
  } catch {
    toast.show({ message: t('groups.collection.toggleFailed'), tone: 'danger' })
  } finally {
    setOptimisticEnabled((prev) => {
      const nextMap = new Map(prev)
      nextMap.delete(group.id)
      return nextMap
    })
    setTogglingGroupIDs((prev) => {
      const nextSet = new Set(prev)
      nextSet.delete(group.id)
      return nextSet
    })
  }
}

async function runCopy(deps: MutationDeps, group: GroupCollectionItemDto): Promise<void> {
  const { apiClient, queryClient, toast, t, navigate, setCopyingGroupIDs } = deps
  setCopyingGroupIDs((prev) => new Set(prev).add(group.id))
  try {
    const result = await copyGroup(apiClient, group.id, createUUID())
    await applyInvalidationPlan(queryClient, mutationInvalidationPlans.group.create)
    toast.show({
      message: t('groups.collection.copySucceeded', { name: result.group_name }),
      tone: 'success',
    })
    // Group detail is astryx-owned — stay in the SPA.
    void navigate({ to: groupDetailHref(result.group_id) })
  } catch {
    toast.show({ message: t('groups.collection.copyFailed'), tone: 'danger' })
  } finally {
    setCopyingGroupIDs((prev) => {
      const nextSet = new Set(prev)
      nextSet.delete(group.id)
      return nextSet
    })
  }
}

/**
 * Row-scoped mutations for the collection (enable toggle, copy). Optimistic
 * enable state lives here so the table can render the intended value before
 * the server round trip lands, then falls back to server truth.
 */
export function useGroupRowMutations() {
  const state = useMutationDeps()
  const { togglingGroupIDs, copyingGroupIDs, optimisticEnabled } = state
  const deps: MutationDeps = state

  async function toggleGroupEnabled(group: GroupCollectionItemDto, next: boolean): Promise<void> {
    if (togglingGroupIDs.has(group.id)) return
    await runToggle(deps, group, next)
  }

  async function copyGroupRecord(group: GroupCollectionItemDto): Promise<void> {
    if (copyingGroupIDs.has(group.id)) return
    await runCopy(deps, group)
  }

  return {
    togglingGroupIDs,
    copyingGroupIDs,
    optimisticEnabled,
    toggleGroupEnabled,
    copyGroupRecord,
  }
}
