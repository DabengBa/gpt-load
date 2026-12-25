import {
  Code,
  Heading,
  Skeleton,
  Stack,
  Table,
  type TableColumn,
  Text,
  Tooltip,
} from '@astryxdesign/core'
import { useMemo, type ReactNode } from 'react'
import { useIntl } from 'react-intl'

import type { HomeStatisticsDto } from '@shared/control/resources/home'
import { pagePath } from '@shared/routing/page-routes'
import { formatEstimatedCost, formatInteger, formatTokens } from '@shared/lib/format'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { useMediaQuery } from '../../app/use-media-query'
import { CostIntegrityNotice } from '../../components/CostIntegrityNotice'
import { HomeSectionHeading } from './home-chrome'

type SpendRow = {
  model: string
  request_count: number
  total_tokens: number
  estimated_cost_nano_usd: number | string
  __skeletonIndex?: number
} & Record<string, unknown>

function modelUsageHref(model: string): string {
  const base = `${pagePath('monitor')}?range=30d`
  return model === '' ? base : `${base}&upstream_model=${encodeURIComponent(model)}`
}

const skeletonWidths = ['72%', '58%', '44%', '36%'] as const
const skeletonRows: SpendRow[] = [0, 1, 2, 3, 4].map((index) => ({
  model: `__skeleton-${index}`,
  request_count: 0,
  total_tokens: 0,
  estimated_cost_nano_usd: '0',
  __skeletonIndex: index,
}))

export function HomeSpend({
  snapshot,
  loading = false,
  selfScoped = false,
}: {
  snapshot: HomeStatisticsDto | null
  loading?: boolean
  selfScoped?: boolean
}) {
  const intl = useIntl()
  const t = useT()
  const narrow = useMediaQuery('(max-width: 560px)')

  const rows: SpendRow[] = useMemo(
    () => (loading ? skeletonRows : ((snapshot?.rankings.models.slice(0, 5) ?? []) as SpendRow[])),
    [loading, snapshot],
  )
  const totalCost =
    snapshot === null
      ? '—'
      : formatEstimatedCost(snapshot.summary.estimated_cost_nano_usd, intl.locale)

  const columns: TableColumn<SpendRow>[] = useMemo(() => {
    const modelName = (model: string): string => model || t('home.ledger.spend.unknownModel')
    const cols: TableColumn<SpendRow>[] = [
      {
        key: 'model',
        header: t('home.ledger.spend.columns.model'),
        renderCell: (row): ReactNode =>
          row.__skeletonIndex !== undefined ? (
            <Skeleton height={12} width={skeletonWidths[0]} />
          ) : (
            <RouteLink
              to={modelUsageHref(row.model)}
              aria-label={t('home.ledger.spend.viewModel', { model: modelName(row.model) })}
            >
              <Code>{modelName(row.model)}</Code>
            </RouteLink>
          ),
      },
      {
        key: 'requests',
        header: t('home.ledger.spend.columns.requests'),
        align: 'end',
        renderCell: (row): ReactNode =>
          row.__skeletonIndex !== undefined ? (
            <Skeleton height={12} width={skeletonWidths[1]} />
          ) : (
            <Text as="span" type="supporting" textWrap="nowrap">
              {formatInteger(row.request_count, intl.locale)}
            </Text>
          ),
      },
    ]
    if (!narrow) {
      cols.push({
        key: 'tokens',
        header: t('home.ledger.spend.columns.tokens'),
        align: 'end',
        renderCell: (row): ReactNode => {
          if (row.__skeletonIndex !== undefined) {
            return <Skeleton height={12} width={skeletonWidths[2]} />
          }
          const exactTokens = t('home.ledger.tokens', {
            count: formatInteger(row.total_tokens, intl.locale),
          })
          return (
            <Tooltip content={exactTokens}>
              <Text as="span" type="supporting" textWrap="nowrap" aria-label={exactTokens}>
                {formatTokens(row.total_tokens, intl.locale)}
              </Text>
            </Tooltip>
          )
        },
      })
    }
    cols.push({
      key: 'cost',
      header: t('home.ledger.spend.columns.cost'),
      align: 'end',
      renderCell: (row): ReactNode =>
        row.__skeletonIndex !== undefined ? (
          <Skeleton height={12} width={skeletonWidths[3]} />
        ) : (
          <Text as="span" type="supporting" textWrap="nowrap">
            {formatEstimatedCost(String(row.estimated_cost_nano_usd), intl.locale)}
          </Text>
        ),
    })
    return cols
  }, [intl, narrow, t])

  return (
    <Stack as="section" direction="vertical" gap={3} aria-labelledby="home-spend-title">
      <HomeSectionHeading
        id="home-spend-title"
        title={t('home.ledger.spend.title')}
        actions={
          <RouteLink to={`${pagePath('monitor')}?range=30d`}>
            {t('home.ledger.spend.viewDetail')}
          </RouteLink>
        }
      />

      {loading ? (
        <Skeleton width={140} height={36} />
      ) : (
        <Stack direction="vertical" gap={2}>
          <Heading level={3}>{totalCost}</Heading>
          {snapshot !== null && (
            <CostIntegrityNotice
              counts={snapshot.summary}
              baseFilters={{ from_ms: snapshot.from_ms, to_ms: snapshot.to_ms }}
              selfScoped={selfScoped}
            />
          )}
        </Stack>
      )}

      <Stack direction="vertical" aria-busy={loading ? 'true' : undefined}>
        {!loading && rows.length === 0 ? (
          <Text as="p" type="supporting" color="secondary" display="block">
            {t('home.ledger.spend.empty')}
          </Text>
        ) : (
          <Table<SpendRow>
            data={rows}
            columns={columns}
            density="compact"
            dividers="rows"
            aria-label={t('home.ledger.spend.caption')}
          />
        )}
      </Stack>
    </Stack>
  )
}
