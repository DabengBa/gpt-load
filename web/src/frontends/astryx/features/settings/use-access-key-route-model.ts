import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate, useRouterState } from '@tanstack/react-router'

import { pagePath } from '@shared/routing/page-routes'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import {
  parseAccessKeyCollectionRouteQuery,
  parseAccessKeyDrawerRoute,
} from '@shared/routing/access-key-collection-route'
import { parseSettingsRouteSection } from '@shared/routing/settings-route'

import { useDebouncedAction } from '../../app/use-debounced-action'

export function useAccessKeyRouteModel() {
  const navigate = useNavigate()
  const { rawSearch, searchStr, pathname } = useRouterState({
    select: (state) => ({
      rawSearch: state.location.search as SharedRouteQuery,
      searchStr: state.location.searchStr,
      pathname: state.location.pathname,
    }),
  })
  const settingsPath = pagePath('settings')
  const credentialsActive = parseSettingsRouteSection(rawSearch) === 'credentials'
  const filters = useMemo(() => parseAccessKeyCollectionRouteQuery(rawSearch), [rawSearch])
  const drawerRoute = useMemo(() => parseAccessKeyDrawerRoute(rawSearch), [rawSearch])
  const drawerOpen = credentialsActive && drawerRoute !== undefined

  const [searchDraft, setSearchDraft] = useState(filters.q ?? '')
  const searchDraftRef = useRef(searchDraft)
  useEffect(() => {
    searchDraftRef.current = searchDraft
  }, [searchDraft])
  const debounce = useDebouncedAction(300)

  // Route → draft sync + canonicalization. Render-phase adjustment mirrors the
  // classic deep watch on route.query (immediate: true).
  const [lastSearchStr, setLastSearchStr] = useState(searchStr)
  if (lastSearchStr !== searchStr) {
    setLastSearchStr(searchStr)
    debounce.cancel()
    setSearchDraft(filters.q ?? '')
  }

  return {
    navigate,
    settingsPath,
    pathname,
    credentialsActive,
    filters,
    drawerRoute,
    drawerOpen,
    searchDraft,
    setSearchDraft,
    searchDraftRef,
    debounce,
  }
}
