import * as stylex from '@stylexjs/stylex'
import {
  InternationalizationProvider,
  Pagination,
  Selector,
  useLocale,
  VStack,
  Text,
} from '@astryxdesign/core'
import { useMemo } from 'react'

import type { RequestLogPageSize } from '@shared/control/resources/request-logs'

import { useT } from '../../app/i18n'
import { styles } from './logs-view.styles'

const logPageSizes: readonly RequestLogPageSize[] = [20, 50, 100]

const paginationLabels: Record<string, Record<string, string>> = {
  'en-US': {
    '@astryx.pagination.previous': 'Previous',
    '@astryx.pagination.next': 'Next',
  },
  'zh-CN': {
    '@astryx.pagination.previous': '上一页',
    '@astryx.pagination.next': '下一页',
  },
}

export function LogsPagination({
  page,
  pageSize,
  resultCount,
  hasNext,
  busy,
  onPrevious,
  onNext,
  onPageSize,
}: {
  page: number
  pageSize: number
  resultCount: number
  hasNext: boolean
  busy: boolean
  onPrevious: () => void
  onNext: () => void
  onPageSize: (size: RequestLogPageSize) => void
}) {
  const t = useT()
  const astryxLocale = useLocale()
  const paginationOverrides = {
    [astryxLocale]: paginationLabels[astryxLocale] ?? paginationLabels['en-US'],
  }
  const pageSizeOptions = useMemo(
    () =>
      logPageSizes.map((size) => ({
        value: String(size),
        label: t('common.pagination.pageSize', { size }),
      })),
    [t],
  )
  return (
    <VStack
      as="nav"
      xstyle={styles.pagination}
      aria-label={t('common.pagination.label')}
      aria-busy={busy || undefined}
    >
      {resultCount > 0 && (
        <Text as="p" display="block" xstyle={styles.summary} data-testid="logs-result-summary">
          {t('monitor.logs.resultSummary', { count: resultCount })}
        </Text>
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
      <InternationalizationProvider locale={astryxLocale} overrides={paginationOverrides}>
        <Pagination
          page={page}
          onChange={(nextPage) => {
            if (nextPage === page - 1) {
              onPrevious()
            } else if (nextPage === page + 1) {
              onNext()
            }
          }}
          hasMore={hasNext}
          isDisabled={busy}
          role="group"
          variant="none"
          size="sm"
        />
      </InternationalizationProvider>
      <span {...stylex.props(styles.pageNumber)}>{page}</span>
    </VStack>
  )
}
