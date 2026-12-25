import {
  InternationalizationProvider,
  Pagination,
  Selector,
  Stack,
  StackItem,
  Text,
  useLocale,
  useMediaQuery,
} from '@astryxdesign/core'
import { useMemo } from 'react'

import type { RequestLogPageSize } from '@shared/control/resources/request-logs'

import { useT } from '../../app/i18n'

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
  const narrow = useMediaQuery('(max-width: 560px)')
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
    <Stack
      as="nav"
      direction="horizontal"
      wrap="wrap"
      align="center"
      justify={narrow ? 'center' : 'end'}
      gap={2}
      paddingBlock={1}
      minHeight={32}
      aria-label={t('common.pagination.label')}
      aria-busy={busy || undefined}
    >
      {resultCount > 0 && (
        <StackItem size={narrow ? 'static' : 'fill'}>
          <Text as="p" display="block" type="supporting" color="secondary" data-testid="logs-result-summary">
            {t('monitor.logs.resultSummary', { count: resultCount })}
          </Text>
        </StackItem>
      )}
      <Stack width={108}>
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
      </Stack>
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
      <Text as="span" type="supporting" color="secondary">
        {page}
      </Text>
    </Stack>
  )
}
