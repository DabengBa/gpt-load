import { Icon, Text, Tooltip } from '@astryxdesign/core'
import { ArrowRightLeft } from 'lucide-react'

import type {
  RequestLogRouteMode,
  RequestLogUpstreamProtocol,
} from '@shared/control/resources/request-logs'
import type { AccessProtocol } from '@shared/control/types'

import { useT } from '../../app/i18n'

/**
 * Protocol-conversion marker for a request log — classic
 * LogProtocolConversion.vue. Only renders when the request was routed through
 * a protocol conversion (`mode === 'converted'`).
 */
export function LogProtocolConversion({
  mode,
  clientProtocol,
  upstreamProtocol,
}: {
  mode: RequestLogRouteMode | null
  clientProtocol: AccessProtocol
  upstreamProtocol: RequestLogUpstreamProtocol | null
}) {
  const t = useT()
  if (mode !== 'converted') return null

  const clientProtocolLabel: string = clientProtocol
  const upstreamProtocolLabel =
    upstreamProtocol === null ? t('monitor.logs.protocolConversion.notRecorded') : upstreamProtocol
  const tooltip =
    upstreamProtocol === null
      ? t('monitor.logs.protocolConversion.tooltipNotRecorded', {
          client: clientProtocolLabel,
        })
      : t('monitor.logs.protocolConversion.tooltip', {
          client: clientProtocolLabel,
          upstream: upstreamProtocolLabel,
        })
  const label = t('monitor.logs.protocolConversion.label', {
    client: clientProtocolLabel,
    upstream: upstreamProtocolLabel,
  })

  return (
    <Tooltip content={tooltip}>
      <Text as="span" type="inherit" color="accent" tabIndex={0} aria-label={label}>
        <Icon icon={ArrowRightLeft} size="sm" />
      </Text>
    </Tooltip>
  )
}
