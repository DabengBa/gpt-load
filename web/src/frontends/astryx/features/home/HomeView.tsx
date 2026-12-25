import type { ComponentProps, ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import {
  Banner,
  Button,
  EmptyState,
  Grid,
  Heading,
  Icon,
  Skeleton,
  Stack,
  Text,
  VisuallyHidden,
} from '@astryxdesign/core'
import { TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useState, useSyncExternalStore } from 'react'

import { healthQueryOptions } from '@shared/control/resources/health'
import type { HomeBaseDto } from '@shared/control/resources/home'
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

function useHomeClock() {
  const [nowMS, setNowMS] = useState(() => Date.now())
  useEffect(() => {
    const timer = window.setInterval(() => setNowMS(Date.now()), 60_000)
    return () => window.clearInterval(timer)
  }, [])
  return nowMS
}

function useHomeRouteLocation() {
  return useRouterState({
    select: (state) => ({
      rawSearch: state.location.search as SharedRouteQuery,
      searchStr: state.location.searchStr,
      pathname: state.location.pathname,
    }),
  })
}

function useHomeViewData() {
  const t = useT()
  const navigate = useNavigate()
  const { apiClient, authSession } = useAppServices()
  const sessionState = useSyncExternalStore(authSession.subscribe, authSession.getState)
  const isAccessKey = sessionState.principalType === 'access_key'
  const isAdmin = sessionState.principalType === 'admin'

  const { rawSearch, searchStr, pathname } = useHomeRouteLocation()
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
  const nowMS = useHomeClock()

  // Server clock offset: server_now_ms stamped at response time vs the
  // reactive dataUpdatedAt receipt stamp — pure render math, equivalent to
  // the classic watch on baseQuery.data.
  const base = baseQuery.data
  const clockOffsetMS = base ? base.server_now_ms - baseQuery.dataUpdatedAt : 0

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
  const { isEmpty, accessKeys, selectedAccessKeyID } = deriveHomeAccessKeySelection(
    base,
    routeState.accessKeyID,
  )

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

  return withWelcomeMode(
    {
      t,
      apiClient,
      isAccessKey,
      isAdmin,
      baseQuery,
      authSession,
      baseLoading,
      base,
      baseRefreshing,
      homeRefreshing,
      statisticsObservedAtMs,
      statisticsSnapshot,
      statisticsLoading,
      statisticsInitialLoading,
      releaseUpdate,
      health,
      uptimeNowMS,
      accessKeys,
      selectedAccessKeyID,
      routeState,
      navigateHome: createHomeNavigator(navigate, homePath, routeState),
    },
    isEmpty,
  )
}

function withWelcomeMode<T extends { isAccessKey: boolean; base: HomeBaseDto | undefined }>(
  data: T,
  isEmpty: boolean,
) {
  return { ...data, welcomeMode: Boolean(isEmpty && !data.isAccessKey && data.base) }
}

function deriveHomeAccessKeySelection(
  base: HomeBaseDto | undefined,
  routeAccessKeyID: number | undefined,
) {
  const isEmpty =
    base?.inventory !== undefined &&
    base.inventory.group_count === 0 &&
    base.inventory.credential_count === 0
  const accessKeys = base?.access_keys ?? []
  const selectedAccessKeyID =
    accessKeys.find(({ id }) => id === routeAccessKeyID)?.id ?? accessKeys[0]?.id ?? null
  return { isEmpty, accessKeys, selectedAccessKeyID }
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
    statisticsObservedAtMs,
    statisticsSnapshot,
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
      <Stack as="section" direction="vertical" gap={3} aria-labelledby="home-title">
        <Heading level={1} id="home-title">
          {t('home.ledger.title')}
        </Heading>
        <Stack direction="vertical" role="alert">
          <EmptyState
            title={t('home.ledger.baseError')}
            icon={<Icon icon={TriangleAlert} size="md" />}
            actions={
              <Button variant="secondary" size="sm" label={t('common.retry')} onClick={retryBase} />
            }
          />
        </Stack>
      </Stack>
    )
  } else if (welcomeMode && base) {
    content = <HomeWelcome base={base} update={releaseUpdate} />
  } else if (base) {
    content = (
      <>
        {baseQuery.isError && (
          <Banner
            status="warning"
            role="status"
            title={t('home.ledger.baseError')}
            endContent={
              <Button variant="secondary" size="sm" label={t('common.retry')} onClick={retryBase} />
            }
          />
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
    <Stack as="section" direction="vertical" gap={4} padding={4} aria-labelledby="home-title">
      <Stack direction="vertical" gap={4} aria-busy={baseRefreshing || undefined}>
        <VisuallyHidden>
          <Text as="span" type="inherit" aria-live="polite">
            {homeRefreshing ? t('home.ledger.loading') : ''}
          </Text>
        </VisuallyHidden>
        {content}
      </Stack>
    </Stack>
  )
}

function HomeLoading({ t }: { t: ReturnType<typeof useT> }) {
  return (
    <Stack direction="vertical" gap={4} role="status" aria-label={t('home.ledger.loading')}>
      <Skeleton height={40} radius={2} />
      <Skeleton height={16} radius={2} />
      <Skeleton height={120} radius={2} />
      <Skeleton height={200} radius={2} />
    </Stack>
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
    <Grid columns={{ minWidth: 520, max: 2, repeat: 'fit' }} gap={5} align="start">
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
      <ContentPanel>
        <HomeSpend snapshot={snapshot} loading={loading} selfScoped={selfScoped} />
      </ContentPanel>
    </Grid>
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
