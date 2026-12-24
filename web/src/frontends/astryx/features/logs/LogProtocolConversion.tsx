import * as stylex from '@stylexjs/stylex'
import { Tooltip, Icon, Text } from '@astryxdesign/core'
import { ArrowRightLeft } from 'lucide-react'

import type {
  RequestLogRouteMode,
  RequestLogUpstreamProtocol,
} from '@shared/control/resources/request-logs'
import type { AccessProtocol } from '@shared/control/types'

import { useT } from '../../app/i18n'

const styles = stylex.create({
  marker: {
    display: 'inline-flex',
    width: { default: 20, '@media (max-width: 860px)': 44 },
    height: { default: 20, '@media (max-width: 860px)': 44 },
    flex: '0 0 auto',
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 'var(--radius-tag)',
    color: 'var(--color-warning)',
    cursor: 'help',
    backgroundColor: {
      default: null,
      '@media (hover: hover)': {
        default: null,
        ':hover': 'color-mix(in srgb, var(--color-warning) 10%, transparent)',
      },
    },
    outlineWidth: { default: null, ':focus-visible': 2 },
    outlineStyle: { default: null, ':focus-visible': 'solid' },
    outlineColor: { default: null, ':focus-visible': 'var(--color-focus)' },
    outlineOffset: { default: null, ':focus-visible': 1 },
  },
})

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
      <Text as="span" type="inherit" xstyle={styles.marker} tabIndex={0} aria-label={label}>
        <Icon icon={ArrowRightLeft} size="sm" />
      </Text>
    </Tooltip>
  )
}
