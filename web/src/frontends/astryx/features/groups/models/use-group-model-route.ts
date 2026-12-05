import { useNavigate } from '@tanstack/react-router'
import type { RefObject } from 'react'

import {
  serializeGroupModelsRouteQuery,
  type GroupModelsRouteState,
} from '@shared/routing/group-detail-route'
import { constrainCollectionSearch } from '@shared/routing/route-query'
import { pagePath } from '@shared/routing/page-routes'

export function useGroupModelRoute(
  groupId: number,
  routeState: GroupModelsRouteState,
  stateRef: RefObject<{ operationBlocked: boolean }>,
) {
  const navigate = useNavigate()

  function navigateRoute(state: GroupModelsRouteState, replace = false): void {
    void navigate({
      to: `${pagePath('groups')}/${groupId}`,
      search: serializeGroupModelsRouteQuery(state),
      replace,
    })
  }

  function updateRoute(patch: Partial<GroupModelsRouteState>, replace = false): void {
    navigateRoute({ ...routeState, ...patch }, replace)
  }

  function setDiscoverySearch(value: string): void {
    if (stateRef.current.operationBlocked) return
    updateRoute({ discoverySearch: constrainCollectionSearch(value) }, true)
  }

  function setDiscoveryFilter(value: 'unadded' | 'all'): void {
    if (stateRef.current.operationBlocked) return
    updateRoute({ discoveryFilter: value })
  }

  function setDiscoveryOpen(open: boolean): void {
    if (stateRef.current.operationBlocked) return
    updateRoute(
      open
        ? { discoveryOpen: true }
        : {
            discoveryOpen: false,
            discoverySearch: undefined,
            discoveryFilter: 'unadded',
          },
    )
  }

  return { setDiscoverySearch, setDiscoveryFilter, setDiscoveryOpen }
}
