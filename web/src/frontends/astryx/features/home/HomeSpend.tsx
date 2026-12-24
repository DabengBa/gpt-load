import * as stylex from '@stylexjs/stylex'
import { Skeleton, Table, type TableColumn, Text, Tooltip } from '@astryxdesign/core'
import type { TablePlugin } from '@astryxdesign/core/Table'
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

const NARROW = '@media (max-width: 560px)'

type SpendRow = {
  model: string
  request_count: number
  total_tokens: number
  estimated_cost_nano_usd: number | string
  __skeletonIndex?: number
} & Record<string, unknown>

const styles = stylex.create({
  section: {
    paddingBottom: 4,
  },
  link: {
    color: 'var(--color-action)',
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
    whiteSpace: 'nowrap',
    textDecoration: {
      default: 'none',
      '@media (hover: hover)': { default: null, ':hover': 'underline' },
    },
  },
  value: {
    margin: '10px 0 16px',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--stat-value)',
    fontWeight: 550,
    lineHeight: 1.05,
    letterSpacing: '-0.03em',
    fontVariantNumeric: 'tabular-nums',
  },
  valueSkeleton: {
    marginTop: 10,
    marginBottom: 18,
  },
  noticeWrap: {
    marginBottom: 14,
  },
  tableWrap: {
    overflowX: 'auto',
  },
  tableSurface: {
    width: '100%',
    fontSize: 'var(--text-sm)',
  },
  headCell: {
    paddingTop: 7,
    paddingBottom: 7,
    paddingInline: 0,
    whiteSpace: 'nowrap',
  },
  cell: {
    paddingTop: 7,
    paddingBottom: 7,
    paddingInline: 0,
    color: 'var(--color-text)',
    verticalAlign: 'middle',
  },
  number: {
    fontFamily: 'var(--font-mono)',
    fontVariantNumeric: 'tabular-nums',
    textAlign: 'right',
    whiteSpace: 'nowrap',
  },
  model: {
    color: 'var(--color-text-muted)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
    maxWidth: {
      default: 'none',
      [NARROW]: '38vw',
    },
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  modelLink: {
    color: {
      default: 'inherit',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-action)' },
    },
    textDecoration: {
      default: 'none',
      '@media (hover: hover)': { default: null, ':hover': 'underline' },
    },
  },
  empty: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    paddingBlock: 'var(--space-3)',
  },
})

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

const spendAppearance: TablePlugin<SpendRow> = {
  rowModel: 'flat',
  transformTable: (props) => ({ ...props, xstyle: [...props.xstyle, styles.tableSurface] }),
  transformHeaderCell: (props) => ({ ...props, xstyle: [...props.xstyle, styles.headCell] }),
  transformBodyCell: (props) => ({ ...props, xstyle: [...props.xstyle, styles.cell] }),
}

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
            <Text as="span" type="inherit" xstyle={styles.model}>
              <RouteLink
                to={modelUsageHref(row.model)}
                aria-label={t('home.ledger.spend.viewModel', { model: modelName(row.model) })}
                {...stylex.props(styles.modelLink)}
              >
                {modelName(row.model)}
              </RouteLink>
            </Text>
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
            <Text as="span" type="inherit" xstyle={styles.number}>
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
              <Text as="span" type="inherit" xstyle={styles.number} aria-label={exactTokens}>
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
          <Text as="span" type="inherit" xstyle={styles.number}>
            {formatEstimatedCost(String(row.estimated_cost_nano_usd), intl.locale)}
          </Text>
        ),
    })
    return cols
  }, [intl, narrow, t])

  return (
    <section {...stylex.props(styles.section)} aria-labelledby="home-spend-title">
      <HomeSectionHeading
        id="home-spend-title"
        title={t('home.ledger.spend.title')}
        actions={
          <RouteLink to={`${pagePath('monitor')}?range=30d`} {...stylex.props(styles.link)}>
            {t('home.ledger.spend.viewDetail')}
          </RouteLink>
        }
      />

      {loading ? (
        <Text as="div" type="inherit" display="block" xstyle={styles.valueSkeleton}>
          <Skeleton width={140} height={36} />
        </Text>
      ) : (
        <>
          <Text as="p" display="block" xstyle={styles.value}>
            {totalCost}
          </Text>
          {snapshot !== null && (
            <Text as="div" type="inherit" display="block" xstyle={styles.noticeWrap}>
              <CostIntegrityNotice
                counts={snapshot.summary}
                baseFilters={{ from_ms: snapshot.from_ms, to_ms: snapshot.to_ms }}
                selfScoped={selfScoped}
              />
            </Text>
          )}
        </>
      )}

      <Text as="div" type="inherit" display="block" xstyle={styles.tableWrap} aria-busy={loading ? 'true' : undefined}>
        {!loading && rows.length === 0 ? (
          <Text as="p" display="block" xstyle={styles.empty}>
            {t('home.ledger.spend.empty')}
          </Text>
        ) : (
          <Table<SpendRow>
            data={rows}
            columns={columns}
            density="compact"
            dividers="rows"
            aria-label={t('home.ledger.spend.caption')}
            plugins={{ appearance: spendAppearance }}
          />
        )}
      </Text>
    </section>
  )
}
