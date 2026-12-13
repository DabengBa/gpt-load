import { useEffect, useRef } from 'react'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { pagePath } from '@shared/routing/page-routes'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import {
  isCanonicalSettingsRouteQuery,
  parseSettingsCredentialsRoute,
  parseSettingsRouteSection,
  serializeSettingsRouteQuery,
  type SettingsRouteSection,
} from '@shared/routing/settings-route'
import { useT } from '../../app/i18n'
import { useSectionNavigation } from '../../app/use-section-navigation'

export function sectionID(section: SettingsRouteSection): string {
  return `settings-${section}`
}

function sectionFromID(id: string): SettingsRouteSection | undefined {
  const section = id.replace(/^settings-/u, '')
  return section === 'routing' ||
    section === 'connection' ||
    section === 'reliability' ||
    section === 'browser-access' ||
    section === 'credentials' ||
    section === 'data-maintenance' ||
    section === 'system'
    ? section
    : undefined
}

export function useSettingsNavigation(ready: boolean) {
  const t = useT()
  const navigate = useNavigate()
  const rawSearch = useRouterState({ select: (state) => state.location.search as SharedRouteQuery })
  const searchStr = useRouterState({ select: (state) => state.location.searchStr })
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const settingsPath = pagePath('settings')
  const routeSection = parseSettingsRouteSection(rawSearch)
  function navItem(section: SettingsRouteSection, label: string) {
    return {
      id: sectionID(section),
      label,
      search: section === routeSection ? (true as const) : serializeSettingsRouteQuery(section),
    }
  }
  const navItems = [
    navItem('routing', t('settings.navigation.routing')),
    navItem('connection', t('settings.navigation.connection')),
    navItem('reliability', t('settings.navigation.reliability')),
    navItem('browser-access', t('settings.navigation.browserAccess')),
    navItem('data-maintenance', t('settings.navigation.dataMaintenance')),
    navItem('credentials', t('settings.navigation.credentials')),
    navItem('system', t('settings.navigation.system')),
  ]
  const { activeSection, selectSection } = useSectionNavigation({
    ids: navItems.map(({ id }) => id),
    initialId: sectionID(routeSection),
    topOffset: 76,
  })

  // Canonicalize non-canonical query (invalid/repeated section), else scrollspy
  // follows URL changes (back/forward, shared links).
  useEffect(() => {
    // Pending transition: the outgoing route still renders while location has
    // moved — a late canonicalization must not resurrect this page.
    if (pathname !== settingsPath) return
    const section = parseSettingsRouteSection(rawSearch)
    const credentials =
      section === 'credentials' ? parseSettingsCredentialsRoute(rawSearch) : undefined
    if (!isCanonicalSettingsRouteQuery(rawSearch, section, credentials)) {
      void navigate({
        to: settingsPath,
        search: serializeSettingsRouteQuery(section, credentials),
        replace: true,
        resetScroll: false,
      })
      return
    }
    selectSection(sectionID(section))
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the search string
  }, [searchStr])

  // Deep-link settle: the scrollspy can't scroll to sections before they mount,
  // and the router's push scroll reset can interrupt — retry once both land.
  const initialSectionSettled = useRef(false)
  useEffect(() => {
    if (!ready || initialSectionSettled.current) return
    initialSectionSettled.current = true
    const target = sectionID(routeSection)
    const frame = requestAnimationFrame(() => selectSection(target, 'auto'))
    const retry = window.setTimeout(() => selectSection(target, 'auto'), 120)
    return () => {
      cancelAnimationFrame(frame)
      window.clearTimeout(retry)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- first-ready latch
  }, [ready])

  const navigateSection = (id: string): void => {
    const section = sectionFromID(id)
    if (section === undefined) return
    selectSection(id)
    if (section === routeSection) return
    void navigate({
      to: settingsPath,
      search: serializeSettingsRouteQuery(section),
      resetScroll: false,
    })
  }

  return { navItems, activeSection, navigateSection, selectSection }
}
