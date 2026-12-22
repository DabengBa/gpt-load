import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
import * as stylex from '@stylexjs/stylex'

const REDUCE_MOTION = '@media (prefers-reduced-motion: reduce)'

const spinKeyframes = stylex.keyframes({
  to: { transform: 'rotate(360deg)' },
})

// Keep in sync with astryx-route-fade-out / astryx-route-fade-in in entry.css.
const viewFadeOutKeyframes = stylex.keyframes({
  from: { opacity: 1 },
  to: { opacity: 0 },
})

const viewFadeInKeyframes = stylex.keyframes({
  from: { opacity: 0, transform: 'translateY(4px)' },
  to: { opacity: 1, transform: 'translateY(0)' },
})

/**
 * Shared StyleX view-transition class for React 19 `<ViewTransition>` route
 * and tab panel swaps. Callers gate activation on `prefers-reduced-motion`
 * (see `components/ViewSwap.tsx`) so reduced-motion users skip snapshots.
 */
export const routeViewTransition = stylex.viewTransitionClass({
  old: {
    animationName: viewFadeOutKeyframes,
    animationDuration: durationVars['--duration-fast'],
    animationTimingFunction: easeVars['--ease-exit'],
    animationFillMode: 'both',
  },
  new: {
    animationName: viewFadeInKeyframes,
    animationDuration: durationVars['--duration-fast'],
    animationTimingFunction: easeVars['--ease-entrance'],
    animationFillMode: 'both',
  },
})

/**
 * Shared StyleX motion primitives with OS `prefers-reduced-motion` fallback.
 * Continuous infinite spinner loops intentionally use `1s linear` rather than
 * theme transition duration tokens (`durationVars`).
 */
export const motionStyles = stylex.create({
  spin: {
    animationName: {
      default: spinKeyframes,
      [REDUCE_MOTION]: 'none',
    },
    animationDuration: '1s',
    animationTimingFunction: 'linear',
    animationIterationCount: 'infinite',
  },
})
