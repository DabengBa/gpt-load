import { Badge, Divider, HStack, Stack, Text, VStack } from '@astryxdesign/core'

import type { MessageId } from '@shared/i18n/message-ids'
import { pagePath } from '@shared/routing/page-routes'
import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { stringifySharedRouteSearch } from '../../app/search-codec'
import { parseDispatchReasonSummary } from './log-detail-summary-parser'

export function DispatchReasonSummary({
  raw,
  clientModel,
}: {
  raw: string
  clientModel: string | null
}) {
  const t = useT()
  const dispatchSummary = parseDispatchReasonSummary(raw)
  if (dispatchSummary === null) return null
  const scheduleModel = clientModel?.trim() ?? ''
  // Deep link contract: schedule_model (never external_model).
  const search = { schedule_model: scheduleModel }
  return (
    <VStack gap={2} paddingBlockStart={2}>
      <Divider />
      <Text as="p" display="block" type="label" color="secondary">
        {t('monitor.logs.dispatchReasonTitle')}
      </Text>
      {dispatchSummary.staticCode !== '' && (
        <Text as="p" display="block" type="supporting">
          {t('monitor.logs.dispatchReasonStaticLabel', {
            reason: t(
              `monitor.logs.dispatchReasonCodes.${dispatchSummary.staticCode}` as MessageId,
            ),
          })}
        </Text>
      )}
      {(dispatchSummary.capacityBlocked || dispatchSummary.reasons.length > 0) && (
        <Stack direction="horizontal" wrap="wrap" gap={1.5}>
          {dispatchSummary.capacityBlocked && (
            <Badge variant="warning" label={t('monitor.logs.dispatchReasonCodes.capacity_full')} />
          )}
          {dispatchSummary.reasons.map(([code, count]) => (
            <Badge
              key={code}
              variant={code === 'capacity_full' ? 'warning' : 'neutral'}
              label={t('monitor.logs.dispatchReasonCount', {
                reason: t(`monitor.logs.dispatchReasonCodes.${code}` as MessageId),
                count,
              })}
            />
          ))}
        </Stack>
      )}
      {scheduleModel !== '' && (
        <HStack>
          <RouteLink to={`${pagePath('schedule')}${stringifySharedRouteSearch(search)}`}>
            {t('monitor.logs.dispatchReasonInspectSchedule')} →
          </RouteLink>
        </HStack>
      )}
    </VStack>
  )
}
