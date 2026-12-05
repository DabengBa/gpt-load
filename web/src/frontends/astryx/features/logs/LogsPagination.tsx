import * as stylex from '@stylexjs/stylex'
import { IconButton, Selector } from '@astryxdesign/core'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useMemo } from 'react'

import type { RequestLogPageSize } from '@shared/control/resources/request-logs'

import { useT } from '../../app/i18n'
import { styles } from './logs-view.styles'

const logPageSizes: readonly RequestLogPageSize[] = [20, 50, 100]

export function LogsPagination({
  page,
  pageSize,
  resultCount,
  hasPrevious,
  hasNext,
  busy,
  onPrevious,
  onNext,
  onPageSize,
}: {
  page: number
  pageSize: number
  resultCount: number
  hasPrevious: boolean
  hasNext: boolean
  busy: boolean
  onPrevious: () => void
  onNext: () => void
  onPageSize: (size: RequestLogPageSize) => void
}) {
  const t = useT()
  const pageSizeOptions = useMemo(
    () =>
      logPageSizes.map((size) => ({
        value: String(size),
        label: t('common.pagination.pageSize', { size }),
      })),
    [t],
  )
  return (
    <nav
      {...stylex.props(styles.pagination)}
      aria-label={t('common.pagination.label')}
      aria-busy={busy || undefined}
    >
      {resultCount > 0 && (
        <p {...stylex.props(styles.summary)} data-testid="logs-result-summary">
          {t('monitor.logs.resultSummary', { count: resultCount })}
        </p>
      )}
      <span {...stylex.props(styles.pageSize)}>
        <Selector
          label={t('common.pagination.pageSizeLabel')}
          isLabelHidden
          variant="ghost"
          size="sm"
          value={String(pageSize)}
          options={pageSizeOptions}
          isDisabled={busy}
          onChange={(value) => {
            const size = Number(value)
            if (size === 20 || size === 50 || size === 100) {
              onPageSize(size)
            }
          }}
        />
      </span>
      <IconButton
        variant="secondary"
        size="sm"
        label={t('common.pagination.previous')}
        icon={<ChevronLeft size={16} aria-hidden />}
        isDisabled={busy || !hasPrevious}
        onClick={onPrevious}
      />
      <span {...stylex.props(styles.pageNumber)}>{page}</span>
      <IconButton
        variant="secondary"
        size="sm"
        label={t('common.pagination.next')}
        icon={<ChevronRight size={16} aria-hidden />}
        isDisabled={busy || !hasNext}
        onClick={onNext}
      />
    </nav>
  )
}
