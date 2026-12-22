import autoAnimate, { type AnimationController } from '@formkit/auto-animate'
import { useCallback, type RefCallback } from 'react'

const REDUCE_MOTION_QUERY = '(prefers-reduced-motion: reduce)'
const DEFAULT_DURATION_MS = 105
const DEFAULT_EASING = 'cubic-bezier(0, 0, 0.2, 1)'

export function parseCssDurationMs(raw: string): number | null {
  const trimmed = raw.trim()
  if (trimmed === '') return null
  if (trimmed.endsWith('ms')) {
    const value = Number.parseFloat(trimmed.slice(0, -2))
    return Number.isFinite(value) && value >= 0 ? value : null
  }
  if (trimmed.endsWith('s')) {
    const value = Number.parseFloat(trimmed.slice(0, -1))
    return Number.isFinite(value) && value >= 0 ? value * 1000 : null
  }
  return null
}

function readThemeMotionOptions(node: HTMLElement): { duration: number; easing: string } {
  if (typeof window === 'undefined' || typeof window.getComputedStyle !== 'function') {
    return { duration: DEFAULT_DURATION_MS, easing: DEFAULT_EASING }
  }
  const style = window.getComputedStyle(node)
  const duration =
    parseCssDurationMs(style.getPropertyValue('--duration-fast')) ?? DEFAULT_DURATION_MS
  const easing = style.getPropertyValue('--ease-move').trim() || DEFAULT_EASING
  return { duration, easing }
}

/**
 * Attaches `@formkit/auto-animate` to a local dynamic list container (add/remove/reorder),
 * reading Astryx theme `--duration-fast` and `--ease-move` tokens at attach time and
 * lazily attaching/destroying across `prefers-reduced-motion: reduce` changes.
 */
export function useMotionList<T extends HTMLElement = HTMLDivElement>(): RefCallback<T> {
  return useCallback((node: T | null) => {
    if (node === null) return

    let controller: AnimationController | null = null
    const attach = () => {
      if (controller !== null) return
      controller = autoAnimate(node, readThemeMotionOptions(node))
    }
    const detach = () => {
      controller?.destroy?.()
      controller = null
    }

    const mql =
      typeof window !== 'undefined' && typeof window.matchMedia === 'function'
        ? window.matchMedia(REDUCE_MOTION_QUERY)
        : null

    if (!mql?.matches) {
      attach()
    }

    const handleMotionChange = (event: MediaQueryListEvent) => {
      if (event.matches) {
        detach()
      } else {
        attach()
      }
    }

    mql?.addEventListener('change', handleMotionChange)

    return () => {
      mql?.removeEventListener('change', handleMotionChange)
      detach()
    }
  }, [])
}
