import { Banner, Button, EmptyState, Icon, Skeleton, Stack } from '@astryxdesign/core'
import { KeyRound, Layers3, Search, TriangleAlert } from 'lucide-react'

import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'

/** Everything the collection renders when it has no table to show. */
export function GroupCollectionSkeleton({ rows, height }: { rows: number; height: number }) {
  const t = useT()
  return (
    <Stack
      gap={2}
      paddingBlockStart={2}
      role="status"
      aria-label={t('groups.collection.loading')}
    >
      {Array.from({ length: rows }, (_, index) => (
        <Skeleton key={index} height={height} radius={2} />
      ))}
    </Stack>
  )
}

export function GroupCollectionError({ onRetry }: { onRetry: () => void }) {
  const t = useT()
  return (
    <Stack paddingBlockStart={3} role="alert">
      <EmptyState
        title={t('groups.collection.errorTitle')}
        description={t('groups.collection.errorDescription')}
        icon={<Icon icon={TriangleAlert} size="md" />}
        actions={
          <Button
            variant="secondary"
            size="sm"
            label={t('groups.collection.retry')}
            onClick={onRetry}
          />
        }
      />
    </Stack>
  )
}

/**
 * A failed background refetch keeps the last good rows on screen; the banner
 * is the only hint that they may be stale.
 */
export function GroupCollectionStaleBanner({ onRetry }: { onRetry: () => void }) {
  const t = useT()
  return (
    <Stack paddingBlockStart={2}>
      <Banner
        status="warning"
        role="status"
        title={t('groups.collection.stale')}
        endContent={
          <Button
            variant="secondary"
            size="sm"
            label={t('groups.collection.retry')}
            onClick={onRetry}
          />
        }
      />
    </Stack>
  )
}

/**
 * Two distinct dead ends: nothing exists yet (import is the way out) versus a
 * filter that matched nothing (reset is the way out).
 */
export function GroupCollectionEmpty({
  variant,
  onReset,
}: {
  variant: 'empty' | 'noResults'
  onReset: () => void
}) {
  const t = useT()
  if (variant === 'noResults') {
    return (
      <EmptyState
        title={t('groups.collection.noResultsTitle')}
        description={t('groups.collection.noResultsDescription')}
        icon={<Icon icon={Search} size="md" />}
        actions={
          <Button
            variant="secondary"
            size="sm"
            label={t('groups.collection.filters.reset')}
            onClick={onReset}
          />
        }
      />
    )
  }
  return (
    <EmptyState
      title={t('groups.collection.emptyTitle')}
      description={t('groups.collection.emptyDescription')}
      icon={<Icon icon={Layers3} size="md" />}
      actions={
        <Button
          variant="secondary"
          size="sm"
          label={t('groups.collection.importCredentials')}
          icon={<Icon icon={KeyRound} size="sm" />}
          href={pagePath('import')}
        />
      }
    />
  )
}
