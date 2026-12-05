import { useNavigate } from '@tanstack/react-router'
import { constrainCollectionSearch } from '@shared/routing/route-query'
import {
  serializeImportRouteQuery,
  type ImportDiscoveryFilter,
  type ImportPanel,
  type ImportRouteState,
} from '@shared/routing/import-route'
import { pagePath } from '@shared/routing/page-routes'

export function useNewGroupImportRoute(routeState: ImportRouteState) {
  const navigate = useNavigate()
  function updateRoute(patch: Partial<ImportRouteState>, replace = false): void {
    const state: ImportRouteState = {
      ...routeState,
      ...patch,
      mode: 'new',
      groupID: undefined,
    }
    void navigate({
      to: pagePath('import'),
      search: serializeImportRouteQuery(state),
      replace,
    })
  }

  function setPanel(panel: ImportPanel | undefined): void {
    updateRoute(
      panel === 'discovery'
        ? { panel }
        : { panel, discoverySearch: undefined, discoveryFilter: 'unadded' },
    )
  }

  function setModelSearch(value: string): void {
    updateRoute({ modelSearch: constrainCollectionSearch(value) }, true)
  }

  function setDiscoverySearch(value: string): void {
    updateRoute({ discoverySearch: constrainCollectionSearch(value) }, true)
  }

  function setDiscoveryFilter(value: ImportDiscoveryFilter): void {
    updateRoute({ discoveryFilter: value })
  }

  return { setPanel, setModelSearch, setDiscoverySearch, setDiscoveryFilter }
}
