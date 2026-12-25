import { Banner, Icon, Stack, Text } from '@astryxdesign/core'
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
    <Banner
      status="warning"
      role="status"
      data-testid="cost-integrity-notice"
      title={
        <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
          <Text as="span" type="supporting" color="secondary">
            {t('home.ledger.costIntegrity.summary')}
          </Text>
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
              >
                {text}
              </RouteLink>
            )
          })}
        </Stack>
      }
    />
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
    <Stack as="span" direction="horizontal" align="center" justify="end" gap={1}>
      <Text as="span" type="inherit">
        {completelyUnpricedOrMissing ? t('home.ledger.costIntegrity.unavailable') : formattedCost}
      </Text>
      <RouteLink to={href} title={hint} aria-label={hint}>
        <Stack as="span" direction="horizontal" align="center" gap={1}>
          <Icon icon={TriangleAlert} size="xsm" />
          <Text as="span" type="supporting" textWrap="nowrap">
            {formatInteger(counts[primary.field], intl.locale)}
          </Text>
        </Stack>
      </RouteLink>
    </Stack>
  )
}
