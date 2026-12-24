import { useCallback, type RefObject } from 'react'
import { useBlocker, type ShouldBlockFn } from '@tanstack/react-router'
import {
  parseScheduleMonitorState,
  scheduleMonitorQuery,
  type ScheduleMonitorState,
} from '@shared/routing/monitor-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import type { SchedulePanelHandle } from '../SchedulePanel'
import type { ScheduleNavigationPrompt } from '../ScheduleView'

export function useScheduleNavigationGuard({
  schedulePath,
  panelRef,
  promptStore,
  latestStateRef,
  isAdmin,
}: {
  schedulePath: string
  panelRef: RefObject<SchedulePanelHandle | null>
  promptStore: {
    get: () => ScheduleNavigationPrompt | null
    set: (prompt: ScheduleNavigationPrompt) => void
  }
  latestStateRef: RefObject<ScheduleMonitorState>
  isAdmin: boolean
}) {
  // This guard owns scheduling drafts only. It must not consume the price
  // editor's shared bypass when that editor opens, closes, or changes price.
  const shouldBlock = useCallback<ShouldBlockFn>(
    ({ current, next, action }) => {
      const source = parseScheduleMonitorState(current.search as SharedRouteQuery)
      const target = parseScheduleMonitorState(next.search as SharedRouteQuery)
      const historyTraversal = action === 'BACK' || action === 'FORWARD' || action === 'GO'
      if (
        next.pathname === schedulePath &&
        source.externalModel === target.externalModel &&
        (!historyTraversal ||
          scheduleMonitorQuery(source).schedule_draft ===
            scheduleMonitorQuery(target).schedule_draft)
      )
        return false
      if (panelRef.current?.pending || promptStore.get() !== null) return true
      if (Object.keys(latestStateRef.current.drafts).length === 0 && !panelRef.current?.invalid)
        return false
      return new Promise<boolean>((resolve) => {
        const prompt = {
          model: source.externalModel ?? '',
          invalid: panelRef.current?.invalid === true,
          target: { pathname: next.pathname, state: target },
          resolve,
        }
        promptStore.set(prompt)
      })
    },
    [schedulePath, panelRef, promptStore, latestStateRef],
  )

  const enableBeforeUnload = useCallback(
    () =>
      Object.keys(latestStateRef.current.drafts).length > 0 ||
      panelRef.current?.pending === true ||
      panelRef.current?.invalid === true,
    [latestStateRef, panelRef],
  )
  useBlocker({ shouldBlockFn: shouldBlock, enableBeforeUnload, disabled: !isAdmin })
}
