import { Tooltip, Icon, Text } from '@astryxdesign/core'
import { ChartNoAxesColumnIncreasing, Zap } from 'lucide-react'
import { useIntl } from 'react-intl'

import { formatLogTokenCount } from '@shared/domain/monitor/log-format'

import { useT } from '../../app/i18n'

/**
 * Classic PricingModeIndicator.vue — tier-threshold or fast-mode hint icon
 * shown next to a cost value.
 */
export function PricingModeIndicator({
  mode,
  contextThresholdTokens,
}: {
  mode: string | null
  contextThresholdTokens: string | null
}) {
  const t = useT()
  const { locale } = useIntl()
  if (contextThresholdTokens !== null) {
    const tierLabel = t('monitor.logs.pricingMode.tierLabel', {
      threshold: formatLogTokenCount(contextThresholdTokens, locale),
    })
    return (
      <Tooltip content={tierLabel}>
        <Text as="span" type="inherit" tabIndex={0} aria-label={tierLabel}>
          <Icon icon={ChartNoAxesColumnIncreasing} size="xsm" />
        </Text>
      </Tooltip>
    )
  }
  if (mode === 'fast') {
    const fastLabel = t('monitor.logs.pricingMode.fastLabel')
    return (
      <Tooltip content={fastLabel}>
        <Text as="span" type="inherit" tabIndex={0} aria-label={fastLabel}>
          <Icon icon={Zap} size="xsm" />
        </Text>
      </Tooltip>
    )
  }
  return null
}
