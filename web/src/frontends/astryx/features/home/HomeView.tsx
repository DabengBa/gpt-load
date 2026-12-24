import type { ComponentProps, ReactNode } from 'react'
import * as stylex from '@stylexjs/stylex'
import { useQuery } from '@tanstack/react-query'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { Button, EmptyState, Skeleton, Icon, Heading, Text } from '@astryxdesign/core'
import { TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useState, useSyncExternalStore } from 'react'

import { healthQueryOptions } from '@shared/control/resources/health'
import { homeBaseQueryOptions } from '@shared/control/resources/home'
import { systemUpdateQueryOptions } from '@shared/control/resources/system-update'
import type { GatewayClientID } from '@shared/domain/home/gateway-clients'
import { pagePath } from '@shared/routing/page-routes'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import {
  isCanonicalHomeRouteQuery,
  parseHomeRouteQuery,
  serializeHomeRouteQuery,
  type HomeRouteState,
} from '@shared/routing/home-route'

import { useStableLoading } from '../../app/collection-loading'
import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { ContentPanel } from '../../components/ContentPanel'
import { useHomeStatistics } from './use-home-statistics'
import { CurrentAccessKeyCard } from './CurrentAccessKeyCard'
import { GatewayConnection } from './GatewayConnection'
import { HomeAttention } from './HomeAttention'
import { HomeSpend } from './HomeSpend'
import { HomeSummary } from './HomeSummary'
import { HomeWelcome } from './HomeWelcome'

const narrow = '@media (max-width: 860px)'
const stacked = '@media (max-width: 1200px)'

const styles = stylex.create({
  page: {
    width: '100%',
    paddingBlock: 12,
    paddingInline: { default: 16, [narrow]: 12 },
  },
  pageInner: {
    width: '100%',
  },
  sheet: {
    position: 'relative',
    display: 'grid',
    minWidth: 0,
    gap: 12,
  },
  workspace: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 1.7fr) minmax(360px, 1fr)',
      [stacked]: 'minmax(0, 1fr)',
    },
    alignItems: 'start',
    gap: 20,
    marginTop: 20,
    minWidth: 0,
  },
  workspaceColumn: {
    minWidth: 0,
  },
  refreshing: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    overflow: 'hidden',
    clip: 'rect(0 0 0 0)',
    whiteSpace: 'nowrap',
  },
  error: {
    display: 'grid',
    gap: 12,
  },
  title: {
    margin: 0,
    fontFamily: 'var(--font-serif)',
    fontSize: 'var(--title-panel)',
    fontWeight: 500,
  },
  skeletonBlock: {
    display: 'grid',
    gap: 'var(--space-4)',
  },
  banner: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-3)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderRadius: 'var(--radius-tag)',
    paddingTop: 'var(--space-2-5)',
    paddingBottom: 'var(--space-2-5)',
    paddingInline: 'var(--space-3)',
    fontSize: 'var(--text-sm)',
  },
  bannerWarning: {
    borderColor: 'color-mix(in srgb, var(--color-warning) 36%, var(--color-border-subtle))',
    backgroundColor: 'var(--color-warning-bg)',
    color: 'var(--color-warning)',
  },
})

function useHomeViewData() {
  const t = useT()
  const navigate = useNavigate()
  const { apiClient, authSession } = useAppServices()
  const sessionState = useSyncExternalStore(authSession.subscribe, authSession.getState)
  const isAccessKey = sessionState.principalType === 'access_key'
  const isAdmin = sessionState.principalType === 'admin'

  const { rawSearch, searchStr, pathname } = useRouterState({
    select: (state) => ({
      rawSearch: state.location.search as SharedRouteQuery,
      searchStr: state.location.searchStr,
      pathname: state.location.pathname,
    }),
  })
  const routeState = useMemo<HomeRouteState>(() => {
    const state = parseHomeRouteQuery(rawSearch)
    return isAccessKey ? { ...state, accessKeyID: undefined } : state
  }, [rawSearch, isAccessKey])
  const homePath = pagePath('home')

  const baseQuery = useQuery(homeBaseQueryOptions(apiClient))

  // 更新检查与首页数据解耦,仅管理员进首页时按需触发一次。
  const updateQuery = useQuery(systemUpdateQueryOptions(apiClient, isAdmin))
  // /api/health 不在 AccessKey 白名单里,必须前端主动 gate。
  const healthQuery = useQuery(healthQueryOptions(apiClient, undefined, !isAccessKey))
  const health = healthQuery.data ?? null

  // 花费固定看近 30 天:首页不提供时间旋钮。
  const statistics = useHomeStatistics({ initialRange: '30d' })

  const [nowMS, setNowMS] = useState(() => Date.now())

  // Server clock offset: server_now_ms stamped at response time vs the
  // reactive dataUpdatedAt receipt stamp — pure render math, equivalent to
  // the classic watch on baseQuery.data.
  const base = baseQuery.data
  const clockOffsetMS = base ? base.server_now_ms - baseQuery.dataUpdatedAt : 0

  useEffect(() => {
    const timer = window.setInterval(() => setNowMS(Date.now()), 60_000)
    return () => window.clearInterval(timer)
  }, [])

  const uptimeNowMS = nowMS + clockOffsetMS
  const releaseUpdate = updateQuery.data?.update ?? null
  const statisticsSnapshot =
    statistics.snapshot.state.kind === 'initial' ? null : statistics.snapshot.state.snapshot
  const statisticsObservedAtMs = statistics.snapshot.lastSuccessfulObservedAtMS
  const statisticsLoading = statistics.snapshot.state.kind === 'initial'
  const baseLoading = useStableLoading(baseQuery.isPending)
  const statisticsInitialLoading = useStableLoading(statisticsLoading)
  const baseRefreshing = base !== undefined && baseQuery.isFetching
  const homeRefreshing = baseRefreshing || statistics.refreshing
  const isEmpty =
    base?.inventory !== undefined &&
    base.inventory.group_count === 0 &&
    base.inventory.credential_count === 0
  const accessKeys = base?.access_keys ?? []
  const selectedAccessKeyID =
    accessKeys.find(({ id }) => id === routeState.accessKeyID)?.id ?? accessKeys[0]?.id ?? null

  useHomeRouteSynchronization({
    pathname,
    homePath,
    rawSearch,
    routeState,
    searchStr,
    base,
    accessKeys,
    navigate,
  })

  return {
    t,
    apiClient,
    isAccessKey,
    isAdmin,
    baseQuery,
    authSession,
    base,
    baseLoading,
    baseRefreshing,
    homeRefreshing,
    statisticsSnapshot,
    statisticsObservedAtMs,
    statisticsLoading,
    statisticsInitialLoading,
    releaseUpdate,
    health,
    uptimeNowMS,
    accessKeys,
    selectedAccessKeyID,
    routeState,
    navigateHome: createHomeNavigator(navigate, homePath, routeState),
    welcomeMode: Boolean(isEmpty && !isAccessKey && base),
  }
}

export function HomeView() {
  const {
    t,
    isAccessKey,
    baseQuery,
    authSession,
    base,
    baseLoading,
    baseRefreshing,
    homeRefreshing,
    statisticsSnapshot,
    statisticsObservedAtMs,
    statisticsLoading,
    statisticsInitialLoading,
    releaseUpdate,
    health,
    uptimeNowMS,
    selectedAccessKeyID,
    routeState,
    navigateHome,
    welcomeMode,
  } = useHomeViewData()

  const retryBase = () => void baseQuery.refetch()
  let content: ReactNode = null
  if (baseQuery.isPending || baseLoading) {
    content = <HomeLoading t={t} />
  } else if (baseQuery.isError && !base) {
    content = (
      <section {...stylex.props(styles.error)} aria-labelledby="home-title">
        <Heading level={1} id="home-title" data-shell-page-title xstyle={styles.title}>
          {t('home.ledger.title')}
        </Heading>
        <Text as="div" type="inherit" display="block" role="alert">
          <EmptyState
            title={t('home.ledger.baseError')}
            icon={<Icon icon={TriangleAlert} size="md" />}
            actions={
              <Button variant="secondary" size="sm" label={t('common.retry')} onClick={retryBase} />
            }
          />
        </Text>
      </section>
    )
  } else if (welcomeMode && base) {
    content = <HomeWelcome base={base} update={releaseUpdate} />
  } else if (base) {
    content = (
      <>
        {baseQuery.isError && (
          <Text as="div" type="inherit" display="block" xstyle={[styles.banner, styles.bannerWarning]} role="status">
            <Icon icon={TriangleAlert} size="xsm" />
            <Text as="span" type="inherit">{t('home.ledger.baseError')}</Text>
            <Button variant="secondary" size="sm" label={t('common.retry')} onClick={retryBase} />
          </Text>
        )}
        <HomeSummary
          base={base}
          update={releaseUpdate}
          observedAtMs={statisticsObservedAtMs}
          uptimeNowMs={uptimeNowMS}
        />
        {!isAccessKey && <HomeAttention health={health} />}
        {base.current_access_key && <CurrentAccessKeyCard keyRecord={base.current_access_key} />}
        <HomeWorkspace
          accessKeys={base.access_keys}
          selectedAccessKeyID={selectedAccessKeyID}
          clientID={routeState.client}
          credential={isAccessKey ? authSession.getAuthKey() : undefined}
          selfScoped={isAccessKey}
          onAccessKeyChange={(id) => {
            if (isAccessKey) return
            navigateHome({ accessKeyID: id })
          }}
          onClientChange={(id: GatewayClientID) => navigateHome({ client: id })}
          snapshot={statisticsSnapshot}
          loading={statisticsLoading || statisticsInitialLoading}
        />
      </>
    )
  }

  return (
    <section {...stylex.props(styles.page)} aria-labelledby="home-title">
      <Text as="div" type="inherit" display="block" xstyle={styles.pageInner}>
        <Text as="div" type="inherit" display="block" xstyle={styles.sheet} aria-busy={baseRefreshing || undefined}>
          <Text as="span" type="inherit" aria-live="polite" xstyle={styles.refreshing}>
            {homeRefreshing ? t('home.ledger.loading') : ''}
          </Text>
          {content}
        </Text>
      </Text>
    </section>
  )
}

function HomeLoading({ t }: { t: ReturnType<typeof useT> }) {
  return (
    <Text as="div" type="inherit" display="block"
      xstyle={styles.skeletonBlock}
      role="status"
      aria-label={t('home.ledger.loading')}
    >
      <Skeleton height={40} radius={2} />
      <Skeleton height={16} radius={2} />
      <Skeleton height={120} radius={2} />
      <Skeleton height={200} radius={2} />
    </Text>
  )
}

function HomeWorkspace({
  accessKeys,
  selectedAccessKeyID,
  clientID,
  credential,
  selfScoped,
  onAccessKeyChange,
  onClientChange,
  snapshot,
  loading,
}: ComponentProps<typeof GatewayConnection> &
  Pick<ComponentProps<typeof HomeSpend>, 'snapshot' | 'loading'>) {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.workspace}>
      <Text as="div" type="inherit" display="block" xstyle={styles.workspaceColumn}>
        <ContentPanel>
          <GatewayConnection
            accessKeys={accessKeys}
            selectedAccessKeyID={selectedAccessKeyID}
            clientID={clientID}
            credential={credential}
            selfScoped={selfScoped}
            onAccessKeyChange={onAccessKeyChange}
            onClientChange={onClientChange}
          />
        </ContentPanel>
      </Text>
      <Text as="div" type="inherit" display="block" xstyle={styles.workspaceColumn}>
        <ContentPanel>
          <HomeSpend snapshot={snapshot} loading={loading} selfScoped={selfScoped} />
        </ContentPanel>
      </Text>
    </Text>
  )
}

function useHomeRouteSynchronization({
  pathname,
  homePath,
  rawSearch,
  routeState,
  searchStr,
  base,
  accessKeys,
  navigate,
}: {
  pathname: string
  homePath: string
  rawSearch: SharedRouteQuery
  routeState: HomeRouteState
  searchStr: string
  base: import('@shared/control/resources/home').HomeBaseDto | undefined
  accessKeys: import('@shared/control/resources/home').HomeBaseDto['access_keys']
  navigate: ReturnType<typeof useNavigate>
}) {
  // Canonicalize non-canonical query params (junk, duplicated keys, raw ints).
  useEffect(() => {
    // Pending transition: the outgoing route still renders while location has
    // moved — a late canonicalization must not resurrect this page.
    if (pathname !== homePath) return
    if (!isCanonicalHomeRouteQuery(rawSearch, routeState)) {
      void navigate({
        to: homePath,
        search: serializeHomeRouteQuery(routeState),
        replace: true,
        resetScroll: false,
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the URL string
  }, [searchStr])

  // A requested access key that isn't in the loaded list drops from the URL —
  // the selector falls back to the first available key.
  const requestedAccessKeyID = routeState.accessKeyID
  useEffect(() => {
    if (pathname !== homePath) return
    if (!base || requestedAccessKeyID === undefined) return
    if (accessKeys.some(({ id }) => id === requestedAccessKeyID)) return
    void navigate({
      to: homePath,
      search: serializeHomeRouteQuery({ ...routeState, accessKeyID: undefined }),
      replace: true,
      resetScroll: false,
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the loaded key list
  }, [base, requestedAccessKeyID])
}

function createHomeNavigator(
  navigate: ReturnType<typeof useNavigate>,
  homePath: string,
  routeState: HomeRouteState,
) {
  function navigateHome(patch: Partial<HomeRouteState>, replace = false): void {
    const next = { ...routeState, ...patch }
    void navigate({
      to: homePath,
      search: serializeHomeRouteQuery(next),
      replace,
      resetScroll: false,
    })
  }

  return navigateHome
}
