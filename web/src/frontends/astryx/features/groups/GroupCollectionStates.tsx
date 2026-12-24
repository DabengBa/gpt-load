import * as stylex from '@stylexjs/stylex'
import { Button, EmptyState, Skeleton, Icon, Text } from '@astryxdesign/core'
import { KeyRound, Layers3, Search, TriangleAlert } from 'lucide-react'

import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'

/** Everything the collection renders when it has no table to show. */
export function GroupCollectionSkeleton({ rows, height }: { rows: number; height: number }) {
  const t = useT()
  return (
    <Text as="div" type="inherit" display="block"
      xstyle={styles.skeletonGrid}
      role="status"
      aria-label={t('groups.collection.loading')}
    >
      {Array.from({ length: rows }, (_, index) => (
        <Skeleton key={index} height={height} radius={2} />
      ))}
    </Text>
  )
}

export function GroupCollectionError({ onRetry }: { onRetry: () => void }) {
  const t = useT()
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.errorBox} role="alert">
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
    </Text>
  )
}

/**
 * A failed background refetch keeps the last good rows on screen; the banner
 * is the only hint that they may be stale.
 */
export function GroupCollectionStaleBanner({ onRetry }: { onRetry: () => void }) {
  const t = useT()
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.staleBanner} role="status">
      <Icon icon={TriangleAlert} size="xsm" />
      <Text as="span" type="inherit">{t('groups.collection.stale')}</Text>
      <Button
        variant="secondary"
        size="sm"
        label={t('groups.collection.retry')}
        onClick={onRetry}
      />
    </Text>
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

const styles = stylex.create({
  skeletonGrid: {
    display: 'grid',
    gap: 'var(--space-2)',
    paddingTop: 'var(--space-2)',
  },
  errorBox: {
    paddingTop: 14,
  },
  staleBanner: {
    marginTop: 'var(--space-2)',
    borderRadius: 'var(--radius-control, 6px)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-warning)',
    backgroundColor:
      'var(--color-warning-bg, color-mix(in srgb, var(--color-warning) 12%, transparent))',
    color: 'var(--color-text)',
    padding: '9px 12px',
    display: 'flex',
    alignItems: 'center',
    gap: 10,
    fontSize: 'var(--text-meta)',
  },
})
