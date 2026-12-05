import type { RefObject } from 'react'

import {
  constrainAccessKeyCollectionSearchQuery,
  type AccessKeyDrawerRoute,
} from '@shared/routing/access-key-collection-route'
import type {
  AccessKeyCollectionFilters,
  AccessKeyCollectionStatus,
} from '@shared/control/types'
import { serializeSettingsRouteQuery } from '@shared/routing/settings-route'

import type { AccessKeyCollectionHandle } from '../access-keys/AccessKeyCollection'
import type { useAccessKeyRouteModel } from './use-access-key-route-model'

type AccessKeyRoute = ReturnType<typeof useAccessKeyRouteModel>

interface AccessKeyCollectionNavigationInputs {
  route: AccessKeyRoute
  collectionRef: RefObject<AccessKeyCollectionHandle | null>
}

export function useAccessKeyCollectionNavigation({
  route,
  collectionRef,
}: AccessKeyCollectionNavigationInputs) {
  const { navigate, settingsPath, filters, drawerRoute, searchDraftRef, debounce, setSearchDraft } =
    route

  function navigateCollection(
    next: AccessKeyCollectionFilters,
    // `undefined` keeps the current drawer (default parameter), so `null` is
    // the explicit "clear the drawer" sentinel — passing `undefined` would
    // silently serialize the drawer params back into the same URL.
    drawer: AccessKeyDrawerRoute | null | undefined = drawerRoute,
    replace = false,
  ): Promise<unknown> {
    collectionRef.current?.conceal()
    return navigate({
      to: settingsPath,
      search: serializeSettingsRouteQuery('credentials', {
        collection: next,
        drawer: drawer ?? undefined,
      }),
      replace,
      resetScroll: false,
    })
  }

  function setDrawerRoute(drawer: AccessKeyDrawerRoute | undefined, replace = false): void {
    void navigateCollection(filters, drawer ?? null, replace)
  }

  function updateConditions(
    patch: Partial<Pick<AccessKeyCollectionFilters, 'q' | 'status'>>,
  ): void {
    void navigateCollection({
      ...filters,
      q: constrainAccessKeyCollectionSearchQuery(searchDraftRef.current),
      ...patch,
      page: 1,
    })
  }

  function onSearchChange(value: string): void {
    setSearchDraft(value)
    if (value === '') {
      // TextInput's hasClear only fires onChange('') — treat it as the classic
      // @clear path: cancel the pending debounce and navigate immediately.
      debounce.cancel()
      if (filters.q !== undefined) updateConditions({ q: undefined })
      return
    }
    debounce.schedule(() => {
      updateConditions({ q: constrainAccessKeyCollectionSearchQuery(searchDraftRef.current) })
    })
  }

  function setStatusFilter(status: AccessKeyCollectionStatus | undefined): void {
    updateConditions({ status })
  }

  function resetConditions(): void {
    debounce.cancel()
    setSearchDraft('')
    void navigateCollection({ page: 1, page_size: 20 })
  }

  function setPage(page: number): void {
    void navigateCollection({ ...filters, page })
  }

  return {
    navigateCollection,
    setDrawerRoute,
    onSearchChange,
    setStatusFilter,
    resetConditions,
    setPage,
  }
}
