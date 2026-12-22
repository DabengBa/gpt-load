import { ViewTransition, useSyncExternalStore, type ReactNode } from 'react'

import { routeViewTransition } from '../theme/motion.styles'

const REDUCE_MOTION_QUERY = '(prefers-reduced-motion: reduce)'

function subscribeReducedMotion(onStoreChange: () => void): () => void {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return () => {}
  }
  const mql = window.matchMedia(REDUCE_MOTION_QUERY)
  mql.addEventListener('change', onStoreChange)
  return () => mql.removeEventListener('change', onStoreChange)
}

function getReducedMotionSnapshot(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false
  }
  return window.matchMedia(REDUCE_MOTION_QUERY).matches
}

function getServerReducedMotionSnapshot(): boolean {
  return false
}

/**
 * Wraps a keyed view (route outlet or tab panel) in React 19 `<ViewTransition>`
 * using the shared StyleX `routeViewTransition` class.
 *
 * - Only animates when `swapKey` changes inside a React transition (`enter` / `exit`),
 *   leaving same-route search/filter updates (`default="none"`) untouched.
 * - Disables snapshots entirely under `prefers-reduced-motion: reduce`.
 */
export function ViewSwap({ swapKey, children }: { swapKey: string; children: ReactNode }) {
  const reducedMotion = useSyncExternalStore(
    subscribeReducedMotion,
    getReducedMotionSnapshot,
    getServerReducedMotionSnapshot,
  )
  if (reducedMotion) {
    return <>{children}</>
  }
  return (
    <ViewTransition
      key={swapKey}
      enter={routeViewTransition}
      exit={routeViewTransition}
      default="none"
    >
      {children}
    </ViewTransition>
  )
}
