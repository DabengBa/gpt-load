import { Skeleton, VStack } from '@astryxdesign/core'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Icon } from '@astryxdesign/core/Icon'
import { Spinner } from '@astryxdesign/core/Spinner'
import { RefreshCw, TriangleAlert } from 'lucide-react'
import type { JSX } from 'react'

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
  const banner = (
    <Banner
      status={state === 'error' ? 'error' : state === 'stale' ? 'warning' : 'info'}
      role={state === 'error' ? 'alert' : 'status'}
      icon={
        state === 'loading' ? (
          <Spinner size="md" />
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
  if (state === 'loading') {
    return (
      <VStack gap={3}>
        {banner}
        <Skeleton height={220} radius={2} />
      </VStack>
    )
  }
  return banner
}
