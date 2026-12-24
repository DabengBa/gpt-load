import { Text } from '@astryxdesign/core'
import { Icon } from '@astryxdesign/core/Icon'
import * as stylex from '@stylexjs/stylex'
import { TriangleAlert } from 'lucide-react'
import { useIntl } from 'react-intl'

import type { RequestLogFilters } from '@shared/control/resources/request-logs'
import { formatInteger } from '@shared/lib/format'
import {
  buildLogsFilterHref,
  costIntegrityLogFilterPatch,
  type CostIntegrityCounts,
  type CostIntegrityKind,
} from '@shared/routing/logs-route'

import { useT } from '../app/i18n'
import { RouteLink } from '../app/route-link'

const styles = stylex.create({
  strip: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-1-5) var(--space-2)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'color-mix(in srgb, var(--color-warning) 35%, var(--color-border-subtle))',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-warning-bg)',
    paddingBlock: 'var(--space-1-5)',
    paddingInline: 'var(--space-2-5)',
    fontSize: 'var(--text-label-xs)',
    color: 'var(--color-warning)',
  },
  icon: {
    flex: 'none',
  },
  label: {
    color: 'var(--color-text-muted)',
  },
  links: {
    display: 'inline-flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 'var(--space-1-5) var(--space-2-5)',
  },
  chip: {
    color: 'var(--color-warning)',
    fontWeight: 600,
    fontVariantNumeric: 'tabular-nums',
    whiteSpace: 'nowrap',
    textDecorationLine: { default: 'underline', ':hover': 'underline' },
    textUnderlineOffset: 2,
  },
  rowWrap: {
    display: 'inline-flex',
    alignItems: 'center',
    justifyContent: 'flex-end',
    gap: 'var(--space-1-5)',
  },
  rowMarker: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-0-75)',
    color: 'var(--color-warning)',
    fontSize: 'var(--text-label-xs)',
    fontWeight: 600,
    whiteSpace: 'nowrap',
    textDecorationLine: { default: 'none', ':hover': 'underline' },
  },
})

const integrityOrder: readonly {
  kind: CostIntegrityKind
  field: keyof CostIntegrityCounts
  labelKey:
    | 'home.ledger.costIntegrity.unpriced'
    | 'home.ledger.costIntegrity.pricingPartial'
    | 'home.ledger.costIntegrity.usageMissing'
    | 'home.ledger.costIntegrity.usagePartial'
}[] = [
  {
    kind: 'unpriced',
    field: 'unpriced_request_count',
    labelKey: 'home.ledger.costIntegrity.unpriced',
  },
  {
    kind: 'pricing_partial',
    field: 'pricing_partial_count',
    labelKey: 'home.ledger.costIntegrity.pricingPartial',
  },
  {
    kind: 'usage_missing',
    field: 'usage_missing_count',
    labelKey: 'home.ledger.costIntegrity.usageMissing',
  },
  {
    kind: 'usage_partial',
    field: 'partial_count',
    labelKey: 'home.ledger.costIntegrity.usagePartial',
  },
]

export function hasCostIntegrityIssues(counts: CostIntegrityCounts): boolean {
  return (
    counts.unpriced_request_count > 0 ||
    counts.pricing_partial_count > 0 ||
    counts.usage_missing_count > 0 ||
    counts.partial_count > 0
  )
}

export function CostIntegrityNotice({
  counts,
  baseFilters,
  selfScoped = false,
}: {
  counts: CostIntegrityCounts
  baseFilters: Partial<RequestLogFilters>
  selfScoped?: boolean
}) {
  const t = useT()
  const intl = useIntl()
  const items = integrityOrder.filter((entry) => counts[entry.field] > 0)
  if (items.length === 0) return null

  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.strip} role="status" data-testid="cost-integrity-notice">
      <Icon icon={TriangleAlert} size="xsm" xstyle={styles.icon} />
      <Text as="span" type="inherit" xstyle={styles.label}>{t('home.ledger.costIntegrity.summary')}</Text>
      <Text as="span" type="inherit" xstyle={styles.links}>
        {items.map((entry) => {
          const text = t(entry.labelKey, {
            count: formatInteger(counts[entry.field], intl.locale),
          })
          return (
            <RouteLink
              key={entry.kind}
              to={buildLogsFilterHref(
                { ...baseFilters, ...costIntegrityLogFilterPatch(entry.kind) },
                selfScoped,
              )}
              aria-label={t('home.ledger.costIntegrity.viewLogs', { label: text })}
              {...stylex.props(styles.chip)}
            >
              {text}
            </RouteLink>
          )
        })}
      </Text>
    </Text>
  )
}

export function CostIntegrityRowValue({
  formattedCost,
  isZeroCost,
  requestCount,
  counts,
  baseFilters,
  selfScoped = false,
}: {
  formattedCost: string
  isZeroCost: boolean
  requestCount: number
  counts: CostIntegrityCounts
  baseFilters: Partial<RequestLogFilters>
  selfScoped?: boolean
}) {
  const t = useT()
  const intl = useIntl()
  const items = integrityOrder.filter((entry) => counts[entry.field] > 0)
  if (items.length === 0) return <>{formattedCost}</>

  const completelyUnpricedOrMissing =
    isZeroCost &&
    requestCount > 0 &&
    counts.unpriced_request_count + counts.usage_missing_count >= requestCount
  const details = items
    .map((entry) => t(entry.labelKey, { count: formatInteger(counts[entry.field], intl.locale) }))
    .join(' · ')
  const primary = items[0]
  const hint = t('home.ledger.costIntegrity.rowHint', { details })
  const href = buildLogsFilterHref(
    { ...baseFilters, ...costIntegrityLogFilterPatch(primary.kind) },
    selfScoped,
  )

  return (
    <Text as="span" type="inherit" xstyle={styles.rowWrap}>
      <Text as="span" type="inherit">
        {completelyUnpricedOrMissing ? t('home.ledger.costIntegrity.unavailable') : formattedCost}
      </Text>
      <RouteLink to={href} title={hint} aria-label={hint} {...stylex.props(styles.rowMarker)}>
        <Icon icon={TriangleAlert} size="xsm" />
        <Text as="span" type="inherit">{formatInteger(counts[primary.field], intl.locale)}</Text>
      </RouteLink>
    </Text>
  )
}
