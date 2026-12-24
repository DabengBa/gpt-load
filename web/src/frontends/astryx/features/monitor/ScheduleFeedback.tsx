import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Icon } from '@astryxdesign/core/Icon'
import { LoaderCircle, RefreshCw, TriangleAlert } from 'lucide-react'
import type { JSX } from 'react'
import { motionStyles } from '../../theme/motion.styles'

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
    <Banner
      status={state === 'error' ? 'error' : state === 'stale' ? 'warning' : 'info'}
      role={state === 'error' ? 'alert' : 'status'}
      icon={
        state === 'loading' ? (
          <Icon icon={LoaderCircle} size="md" xstyle={motionStyles.spin} />
        ) : (
          <Icon icon={TriangleAlert} size={state === 'stale' ? 'sm' : 'md'} />
        )
      }
      title={message}
      endContent={
        state !== 'loading' && retryLabel !== undefined ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            label={retryLabel}
            icon={<Icon icon={RefreshCw} size="sm" />}
            onClick={onRetry}
          />
        ) : undefined
      }
    />
  )
}
