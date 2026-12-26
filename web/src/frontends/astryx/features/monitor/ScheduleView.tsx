import { Button, Heading, Layout, LayoutContent, Stack, VStack } from '@astryxdesign/core'
import { useNavigate, useRouterState } from '@tanstack/react-router'
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { useIntl } from 'react-intl'

import { pagePath } from '@shared/routing/page-routes'
import {
  parseScheduleMonitorState,
  scopeAccessKeyScheduleMonitorState,
  sameMonitorQuery,
  scheduleMonitorQuery,
  type ScheduleDrafts,
  type ScheduleMonitorState,
} from '@shared/routing/monitor-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'

import { useAppServices } from '../../app/services'
import { useT } from '../../app/i18n'

import { SchedulePanel, type SchedulePanelHandle } from './SchedulePanel'
import { ScheduleAccessReadOnly } from './ScheduleAccessReadOnly'
import { ModelUpstreamDrawer, type ModelUpstreamDrawerHandle } from '../models/ModelUpstreamDrawer'
import { ModelPriceToolsDrawer } from '../models/ModelPriceToolsDrawer'
import { useScheduleLabels } from './parts/useScheduleLabels'
import { useScheduleNavigation } from './parts/useScheduleNavigation'
import { ScheduleNavigationDialog } from './parts/ScheduleNavigationDialog'
import { useScheduleNavigationGuard } from './parts/useScheduleNavigationGuard'

// The router waits for a decision inside a transition. Like the unsaved-changes
// guard, publish the pending decision outside that transition.
function createNavigationPrompt() {
  let current: ScheduleNavigationPrompt | null = null
  const listeners = new Set<() => void>()
  return {
    get: () => current,
    set: (prompt: ScheduleNavigationPrompt | null) => {
      current = prompt
      for (const notify of listeners) notify()
    },
    subscribe: (notify: () => void) => {
      listeners.add(notify)
      return () => {
        listeners.delete(notify)
      }
    },
  }
}

export interface ScheduleNavigationPrompt {
  model: string
  invalid: boolean
  target: { pathname: string; state: ScheduleMonitorState }
  resolve: (blocked: boolean) => void
}

interface ScheduleViewPresentationProps {
  isAdmin: boolean
  isCanonicalQuery: boolean
  scheduleState: ScheduleMonitorState

  panelRef: React.RefObject<SchedulePanelHandle | null>
  drawerRef: React.RefObject<ModelUpstreamDrawerHandle | null>
  navigationPrompt: ScheduleNavigationPrompt | null
  switchError: string
  switchSaving: boolean
  suppressDraftNavigationRef: React.RefObject<boolean>
  updateScheduleContext: ReturnType<typeof useScheduleNavigation>['updateScheduleContext']
  commitScheduleContext: ReturnType<typeof useScheduleNavigation>['commitScheduleContext']
  openPrice: ReturnType<typeof useScheduleNavigation>['openPrice']
  withDrawerBypass: ReturnType<typeof useScheduleNavigation>['withDrawerBypass']
  navigateScheduleState: ReturnType<typeof useScheduleNavigation>['navigateScheduleState']
  finishNavigation: (blocked: boolean) => void
  discardAndContinue: () => void
  saveAndContinue: () => Promise<void>
}

function ScheduleViewPresentation({
  isAdmin,
  isCanonicalQuery,
  scheduleState,

  panelRef,
  drawerRef,
  navigationPrompt,
  switchError,
  switchSaving,
  suppressDraftNavigationRef,
  updateScheduleContext,
  commitScheduleContext,
  openPrice,
  withDrawerBypass,
  navigateScheduleState,
  finishNavigation,
  discardAndContinue,
  saveAndContinue,
}: ScheduleViewPresentationProps) {
  const t = useT()
  const intl = useIntl()
  const scheduleLabels = useScheduleLabels()
  const [priceToolsOpen, setPriceToolsOpen] = useState(false)
  return (
    <VStack height="calc(100dvh - 64px)" width="100%">
      <Layout
        height="fill"
        content={
          <LayoutContent isScrollable>
            <Stack
              as="section"
              direction="vertical"
              gap={2}
              padding={4}
              aria-labelledby="schedule-title"
            >
              <Stack direction="vertical" gap={2} data-testid="schedule-page">
                <Stack direction="horizontal" align="center" justify="between" gap={3} wrap="wrap">
                  <Heading level={1} id="schedule-title">
                    {t('shell.schedule')}
                  </Heading>
                  {isAdmin && isCanonicalQuery && (
                    <Button
                      variant="secondary"
                      size="sm"
                      label={t('modelPrices.tools.open')}
                      onClick={() => setPriceToolsOpen(true)}
                    />
                  )}
                </Stack>
                {isAdmin && isCanonicalQuery && (
                  <Stack direction="vertical" paddingBlockStart={2}>
                    <SchedulePanel
                      ref={panelRef}
                      externalModel={scheduleState.externalModel}
                      selectedRow={scheduleState.selectedRow}
                      sourceGroupId={scheduleState.sourceGroupId}
                      drafts={scheduleState.drafts}
                      labels={scheduleLabels}
                      locale={intl.locale}
                      onChangeContext={commitScheduleContext}
                      onDraftChange={(drafts: ScheduleDrafts) => {
                        if (!suppressDraftNavigationRef.current)
                          updateScheduleContext({ drafts }, 'replace')
                      }}
                      onRowChange={(row) => updateScheduleContext({ selectedRow: row }, 'replace')}
                      onSaved={(_, clearDrafts) => {
                        if (!suppressDraftNavigationRef.current)
                          updateScheduleContext(clearDrafts ? { drafts: {} } : {}, 'replace')
                      }}
                      onRecovered={() => updateScheduleContext({}, 'replace')}

                      onOpenPrice={(priceID) => void openPrice(priceID)}
                    />
                  </Stack>
                )}
                {!isAdmin && isCanonicalQuery && (
                  <ScheduleAccessReadOnly
                    key={scheduleState.externalModel}
                    externalModel={scheduleState.externalModel}
                  />
                )}
              </Stack>
            </Stack>
          </LayoutContent>
        }
        footer={<Stack id="schedule-save-bar-target" />}
      />
      {isAdmin && isCanonicalQuery && (
        <ModelUpstreamDrawer
          ref={drawerRef}
          isOpen={scheduleState.selectedPriceID !== undefined}
          priceId={scheduleState.selectedPriceID ?? null}
          onClose={() => {
            drawerRef.current?.discardChanges()
            void withDrawerBypass(() =>
              navigateScheduleState({ ...scheduleState, selectedPriceID: undefined }, 'replace'),
            )
          }}
        />
      )}
      {isAdmin && isCanonicalQuery && (
        <ModelPriceToolsDrawer
          isOpen={priceToolsOpen}
          onClose={() => setPriceToolsOpen(false)}
          onEditPrice={(priceID) => {
            setPriceToolsOpen(false)
            void openPrice(priceID)
          }}
        />
      )}
      <ScheduleNavigationDialog
        open={navigationPrompt !== null}
        model={navigationPrompt?.model ?? ''}
        invalid={navigationPrompt?.invalid === true}
        switchError={switchError}
        switchSaving={switchSaving}
        onStay={() => finishNavigation(true)}
        onDiscard={discardAndContinue}
        onSave={saveAndContinue}
      />
    </VStack>
  )
}

async function saveAndContinueWithPanel(
  panel: { save: () => Promise<boolean> } | null,
  switchSaving: boolean,
  setSwitchSaving: (saving: boolean) => void,
  setSwitchError: (error: string) => void,
  suppressDraftNavigationRef: { current: boolean },
  saveSwitchFailedLabel: string,
  finishNavigation: (blocked: boolean) => void,
): Promise<void> {
  if (switchSaving) return
  setSwitchSaving(true)
  setSwitchError('')
  // Replacing the current draft URL would cancel the blocked navigation.
  // The destination already omits the old model's draft, so save locally
  // and let that original navigation commit only after the PATCH succeeds.
  suppressDraftNavigationRef.current = true
  let saved: boolean | undefined
  try {
    saved = await panel?.save()
  } finally {
    suppressDraftNavigationRef.current = false
    setSwitchSaving(false)
  }
  if (saved === true) finishNavigation(false)
  else setSwitchError(saveSwitchFailedLabel)
}

export function ScheduleView() {
  const t = useT()
  const navigate = useNavigate()
  const { authSession } = useAppServices()
  const sessionState = useSyncExternalStore(authSession.subscribe, authSession.getState)
  const isAdmin = sessionState.principalType === 'admin'

  const { rawSearch, searchStr, pathname } = useRouterState({
    select: (state) => ({
      rawSearch: state.location.search as SharedRouteQuery,
      searchStr: state.location.searchStr,
      pathname: state.location.pathname,
    }),
  })
  const schedulePath = pagePath('schedule')

  const scheduleState = useMemo(() => {
    const state = parseScheduleMonitorState(rawSearch)
    return isAdmin ? state : scopeAccessKeyScheduleMonitorState(state)
  }, [rawSearch, isAdmin])
  const canonicalQuery = useMemo(() => scheduleMonitorQuery(scheduleState), [scheduleState])
  const isCanonicalQuery = sameMonitorQuery(rawSearch, canonicalQuery)

  useCanonicalScheduleQuery({
    pathname,
    schedulePath,
    isCanonicalQuery,
    canonicalQuery,
    searchStr,
    navigate,
  })

  // Classic pendingScheduleState: consecutive draft/row replaces must merge
  // onto the in-flight target, not the last committed URL. Kept in a ref —
  // rendering always follows the committed location.
  const pendingStateRef = useRef<ScheduleMonitorState | null>(null)
  const pendingGenerationRef = useRef(0)
  const drawerRef = useRef<ModelUpstreamDrawerHandle>(null)
  const panelRef = useRef<SchedulePanelHandle>(null)
  const [promptStore] = useState(createNavigationPrompt)
  const navigationPrompt = useSyncExternalStore(promptStore.subscribe, promptStore.get)
  const [switchSaving, setSwitchSaving] = useState(false)
  const [switchError, setSwitchError] = useState('')
  const suppressDraftNavigationRef = useRef(false)
  const clearHistoryDraftRef = useRef(false)
  const latestStateRef = useRef(scheduleState)
  const latestPathRef = useRef(pathname)
  useEffect(() => {
    latestStateRef.current = scheduleState
    latestPathRef.current = pathname
  }, [scheduleState, pathname])

  useScheduleNavigationGuard({
    schedulePath,
    panelRef,
    promptStore,
    latestStateRef,

    isAdmin,
  })

  function finishNavigation(blocked: boolean): void {
    const prompt = promptStore.get()
    if (prompt && blocked) {
      pendingGenerationRef.current += 1
      pendingStateRef.current = null
    }
    if (
      prompt &&
      !blocked &&
      prompt.target.pathname === schedulePath &&
      prompt.model === prompt.target.state.externalModel &&
      Object.keys(prompt.target.state.drafts).length > 0
    ) {
      clearHistoryDraftRef.current = true
    }
    setSwitchError('')
    promptStore.set(null)
    prompt?.resolve(blocked)
  }

  useEffect(() => {
    if (!clearHistoryDraftRef.current || promptStore.get() !== null) return
    clearHistoryDraftRef.current = false
    if (pathname !== schedulePath || Object.keys(scheduleState.drafts).length === 0) return
    void navigate({
      to: schedulePath,
      search: scheduleMonitorQuery({ ...scheduleState, drafts: {} }),
      replace: true,
      resetScroll: false,
    })
  }, [pathname, schedulePath, scheduleState, navigate, promptStore])

  function discardAndContinue(): void {
    suppressDraftNavigationRef.current = true
    panelRef.current?.discard()
    suppressDraftNavigationRef.current = false
    finishNavigation(false)
  }

  function saveAndContinue(): Promise<void> {
    return saveAndContinueWithPanel(
      panelRef.current,
      switchSaving,
      setSwitchSaving,
      setSwitchError,
      suppressDraftNavigationRef,
      t('monitor.schedule.detail.saveSwitchFailed'),
      finishNavigation,
    )
  }

  const {
    withDrawerBypass,
    openPrice,
    navigateScheduleState,
    updateScheduleContext,
    commitScheduleContext,
  } = useScheduleNavigation({
    drawerRef,
    pendingStateRef,
    pendingGenerationRef,
    latestStateRef,
    latestPathRef,
    suppressDraftNavigationRef,
    schedulePath,
    scheduleState,
    rawSearch,
    navigate,
  })

  return (
    <ScheduleViewPresentation
      isAdmin={isAdmin}
      isCanonicalQuery={isCanonicalQuery}
      scheduleState={scheduleState}

      panelRef={panelRef}
      drawerRef={drawerRef}
      navigationPrompt={navigationPrompt}
      switchError={switchError}
      switchSaving={switchSaving}
      suppressDraftNavigationRef={suppressDraftNavigationRef}
      updateScheduleContext={updateScheduleContext}
      commitScheduleContext={commitScheduleContext}
      openPrice={openPrice}
      withDrawerBypass={withDrawerBypass}
      navigateScheduleState={navigateScheduleState}
      finishNavigation={finishNavigation}
      discardAndContinue={discardAndContinue}
      saveAndContinue={saveAndContinue}
    />
  )
}

function useCanonicalScheduleQuery({
  pathname,
  schedulePath,
  isCanonicalQuery,
  canonicalQuery,
  searchStr,
  navigate,
}: {
  pathname: string
  schedulePath: string
  isCanonicalQuery: boolean
  canonicalQuery: ReturnType<typeof scheduleMonitorQuery>
  searchStr: string
  navigate: ReturnType<typeof useNavigate>
}) {
  // Classic deep watch on route.query (immediate): canonicalize by replace.
  useEffect(() => {
    // Pending transition: the outgoing route still renders while location has
    // moved — a late canonicalization must not resurrect this page.
    if (pathname !== schedulePath) return
    if (!isCanonicalQuery) {
      void navigate({
        to: schedulePath,
        search: canonicalQuery,
        replace: true,
        resetScroll: false,
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the URL string
  }, [searchStr])
}
