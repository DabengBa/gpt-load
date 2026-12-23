import { Heading } from '@astryxdesign/core/Heading'
import * as stylex from '@stylexjs/stylex'

import { useNavigate, useRouterState } from '@tanstack/react-router'

import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'

import { pagePath } from '@shared/routing/page-routes'
import {
  normalizeAccessKeyMonitorQuery,
  normalizeMonitorQuery,
  sameMonitorQuery,
} from '@shared/routing/monitor-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'

import { useAppServices } from '../../app/services'
import { useT } from '../../app/i18n'
import { UsageTab, type UsageTabHandle } from './UsageTab'

const styles = stylex.create({
  page: {
    display: 'grid',
    minWidth: 0,
    width: '100%',
    alignContent: 'start',
    gap: 'var(--space-2)',
    paddingBlock: 'var(--space-3)',
    paddingInline: {
      default: 'var(--space-4)',
      '@media (max-width: 800px)': 'var(--space-3)',
    },
  },

  title: {
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
  },
})

async function refreshUsageTab(
  usageTabRef: { current: UsageTabHandle | null },
  refreshPending: boolean,
  setRefreshPending: (pending: boolean) => void,
): Promise<void> {
  if (!usageTabRef.current || refreshPending) return
  setRefreshPending(true)
  await usageTabRef.current.refresh().finally(() => {
    setRefreshPending(false)
  })
}

export function MonitorView() {
  const t = useT()
  const navigate = useNavigate()
  const { authSession } = useAppServices()
  const sessionState = useSyncExternalStore(authSession.subscribe, authSession.getState)
  const isAccessKey = sessionState.principalType === 'access_key'

  const { rawSearch, searchStr, pathname } = useRouterState({
    select: (state) => ({
      rawSearch: state.location.search as SharedRouteQuery,
      searchStr: state.location.searchStr,
      pathname: state.location.pathname,
    }),
  })
  const monitorPath = pagePath('monitor')

  const canonicalQuery = useMemo(
    () =>
      isAccessKey ? normalizeAccessKeyMonitorQuery(rawSearch) : normalizeMonitorQuery(rawSearch),
    [rawSearch, isAccessKey],
  )
  const isCanonicalQuery = sameMonitorQuery(rawSearch, canonicalQuery)

  // Classic deep watch on route.query (immediate): canonicalize by replace.
  useEffect(() => {
    // Pending transition: the outgoing route still renders while location has
    // moved — a late canonicalization must not resurrect this page.
    if (pathname !== monitorPath) return
    if (!isCanonicalQuery) {
      void navigate({
        to: monitorPath,
        search: canonicalQuery,
        replace: true,
        resetScroll: false,
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the URL string
  }, [searchStr])

  const usageTabRef = useRef<UsageTabHandle | null>(null)
  const [usageRefreshPending, setUsageRefreshPending] = useState(false)

  function refreshUsage(): void {
    void refreshUsageTab(usageTabRef, usageRefreshPending, setUsageRefreshPending)
  }

  return (
    <section {...stylex.props(styles.page)} aria-labelledby="monitor-title">
      <Heading level={1} id="monitor-title" data-shell-page-title xstyle={styles.title}>
        {t('monitor.title')}
      </Heading>

      {isCanonicalQuery && (
        <UsageTab
          handleRef={usageTabRef}
          refreshPending={usageRefreshPending}
          onRefresh={refreshUsage}
        />
      )}
    </section>
  )
}
