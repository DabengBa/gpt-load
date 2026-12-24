import { Text } from '@astryxdesign/core'
import { Icon } from '@astryxdesign/core/Icon'
import * as stylex from '@stylexjs/stylex'
import { Button } from '@astryxdesign/core/Button'
import { LoaderCircle, RefreshCw, TriangleAlert } from 'lucide-react'
import type { JSX } from 'react'
import { motionStyles } from '../../theme/motion.styles'

const touch = '@media (pointer: coarse)'

const styles = stylex.create({
  // QueryFeedback port (loading/error/stale strips).
  feedback: {
    display: 'flex',
    minHeight: 48,
    alignItems: 'center',
    gap: 'var(--space-2)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-muted)',
    padding: 'var(--space-3)',
  },
  feedbackError: {
    borderColor: 'var(--color-danger)',
    backgroundColor: 'var(--color-danger-bg)',
    color: 'var(--color-danger)',
  },
  feedbackStale: {
    borderColor: 'color-mix(in srgb, var(--color-warning) 32%, var(--color-border-subtle))',
    backgroundColor: 'var(--color-warning-bg)',
    color: 'var(--color-warning)',
    paddingTop: 9,
    paddingBottom: 9,
    paddingInline: 11,
    fontSize: 'var(--text-sm)',
  },
  feedbackText: {
    minWidth: 0,
    flexGrow: 1,
    flexShrink: 1,
    flexBasis: 'auto',
  },
  feedbackRetry: {
    display: 'inline-flex',
    flex: 'none',
    minHeight: { default: 44, [touch]: 'var(--touch-target)' },
    alignItems: 'center',
    gap: 'var(--space-1)',
    marginLeft: 'auto',
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: 'inherit',
    fontWeight: 650,
    whiteSpace: 'nowrap',
    cursor: 'pointer',
  },
  feedbackRetryStale: {
    minHeight: { default: 'var(--control-compact)', [touch]: 'var(--touch-target)' },
  },
})

export function ScheduleFeedback({
  state,
  message,
  retryLabel,
  onRetry,
}: {
  state: 'loading' | 'error' | 'stale'
  message: string
  retryLabel?: string
  onRetry?: () => void
}): JSX.Element {
  return (
    <Text as="div" type="inherit" display="block"
      xstyle={[styles.feedback,
        state === 'error' && styles.feedbackError,
        state === 'stale' && styles.feedbackStale]}
      role={state === 'error' ? 'alert' : 'status'}
    >
      {state === 'loading' ? (
        <Icon icon={LoaderCircle} size="md" xstyle={motionStyles.spin} />
      ) : (
        <Icon icon={TriangleAlert} size={state === 'stale' ? 'sm' : 'md'} />
      )}
      <Text as="span" type="inherit" xstyle={styles.feedbackText}>{message}</Text>
      {state !== 'loading' && retryLabel !== undefined && (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          xstyle={[styles.feedbackRetry, state === 'stale' && styles.feedbackRetryStale]}
          label={retryLabel}
          icon={<Icon icon={RefreshCw} size="sm" />}
          onClick={onRetry}
        />
      )}
    </Text>
  )
}
