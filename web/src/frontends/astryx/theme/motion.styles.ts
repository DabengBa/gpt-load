import * as stylex from '@stylexjs/stylex'

const REDUCE_MOTION = '@media (prefers-reduced-motion: reduce)'

const spinKeyframes = stylex.keyframes({
  to: { transform: 'rotate(360deg)' },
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
