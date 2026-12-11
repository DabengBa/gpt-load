import type { RefObject } from 'react'
import { useNavigate } from '@tanstack/react-router'
import {
  sameMonitorQuery,
  scheduleMonitorQuery,
  type ScheduleMonitorState,
} from '@shared/routing/monitor-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import type { ModelUpstreamDrawerHandle } from '../../models/ModelUpstreamDrawer'

interface ScheduleNavigationContext {
  drawerRef: RefObject<ModelUpstreamDrawerHandle | null>
  pendingStateRef: RefObject<ScheduleMonitorState | null>
  pendingGenerationRef: RefObject<number>
  latestStateRef: RefObject<ScheduleMonitorState>
  latestPathRef: RefObject<string>
  suppressDraftNavigationRef: RefObject<boolean>
  schedulePath: string
  scheduleState: ScheduleMonitorState
  rawSearch: SharedRouteQuery
  navigate: ReturnType<typeof useNavigate>
}

export function useScheduleNavigation({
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
}: ScheduleNavigationContext) {
  function withDrawerBypass(navigateState: () => Promise<void>): Promise<void> {
    return drawerRef.current?.runWithoutPrompt(navigateState) ?? navigateState()
  }

  async function openPrice(priceID: number): Promise<void> {
    const initial = pendingStateRef.current ?? latestStateRef.current
    if (priceID === initial.selectedPriceID) return
    if (drawerRef.current && !(await drawerRef.current.confirmDiscardSwitch())) return
    const current = pendingStateRef.current ?? latestStateRef.current
    if (latestPathRef.current !== schedulePath || current.externalModel !== initial.externalModel)
      return
    drawerRef.current?.discardChanges()
    await withDrawerBypass(() =>
      navigateScheduleState({ ...current, selectedPriceID: priceID }, 'push'),
    )
  }

  async function navigateScheduleState(
    next: ScheduleMonitorState,
    method: 'push' | 'replace',
  ): Promise<void> {
    pendingGenerationRef.current += 1
    const generation = pendingGenerationRef.current
    pendingStateRef.current = next
    await navigate({
      to: schedulePath,
      search: scheduleMonitorQuery(next),
      replace: method === 'replace',
      resetScroll: false,
    })
    if (generation !== pendingGenerationRef.current) return
    pendingStateRef.current = null
  }

  function updateScheduleContext(
    next: Partial<ScheduleMonitorState>,
    method: 'push' | 'replace',
  ): void {
    if (latestPathRef.current !== schedulePath || suppressDraftNavigationRef.current) return
    const current = pendingStateRef.current ?? latestStateRef.current
    const contextChanged =
      next.externalModel !== undefined && next.externalModel !== current.externalModel
    const nextState: ScheduleMonitorState = contextChanged
      ? { ...current, ...next, selectedRow: undefined, sourceGroupId: undefined, drafts: {} }
      : { ...current, ...next }
    void navigateScheduleState(nextState, method)
  }

  // Classic commitScheduleContext: context commits push; draft/row churn stays
  // replace-only so it never pollutes history.
  async function commitScheduleContext(context: { externalModel?: string }): Promise<void> {
    const current = pendingStateRef.current ?? scheduleState
    const externalModel = context.externalModel?.trim() || undefined
    const contextChanged = externalModel !== current.externalModel

    if (contextChanged && drawerRef.current && !(await drawerRef.current.confirmDiscardSwitch()))
      return
    if (contextChanged) drawerRef.current?.discardChanges()
    const next: ScheduleMonitorState = contextChanged
      ? {
          ...current,
          externalModel,
          selectedRow: undefined,
          sourceGroupId: undefined,
          drafts: {},
          selectedPriceID: undefined,
        }
      : { ...current, externalModel }
    if (sameMonitorQuery(rawSearch, scheduleMonitorQuery(next))) return
    void navigateScheduleState(next, 'push')
  }

  return {
    withDrawerBypass,
    openPrice,
    navigateScheduleState,
    updateScheduleContext,
    commitScheduleContext,
  }
}
