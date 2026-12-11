import { useNavigate } from '@tanstack/react-router'

import { pagePath } from '@shared/routing/page-routes'
import type { SharedRouteQueryRaw } from '@shared/routing/route-query'

import { stringifySharedRouteSearch } from '../../app/search-codec'

export function useLogsViewNavigation(): (
  query: SharedRouteQueryRaw,
  replace?: boolean,
) => Promise<unknown> {
  const navigate = useNavigate()
  return function navigateLogs(query: SharedRouteQueryRaw, replace = false): Promise<unknown> {
    return navigate({
      href: `${pagePath('logs')}${stringifySharedRouteSearch(query)}`,
      resetScroll: false,
      replace,
    })
  }
}
