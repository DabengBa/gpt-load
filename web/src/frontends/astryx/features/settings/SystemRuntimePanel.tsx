import {
  Badge,
  Banner,
  Button,
  Code,
  Divider,
  Icon,
  Skeleton,
  Stack,
  StackItem,
  Text,
  VisuallyHidden,
} from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import { RefreshCw } from 'lucide-react'
import { useIntl } from 'react-intl'

import { systemRuntimeQueryOptions } from '@shared/control/resources/system-runtime'
import { formatDuration, formatInteger } from '@shared/lib/format'
import { pagePath } from '@shared/routing/page-routes'

import { useStableLoading } from '../../app/collection-loading'
import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { useAppServices } from '../../app/services'

function formatBytesCompact(bytes: number, locale: string): string {
  const formatter = new Intl.NumberFormat(locale, { maximumFractionDigits: 1 })
  if (bytes < 1024) return `${formatter.format(bytes)} B`
  const kib = bytes / 1024
  if (kib < 1024) return `${formatter.format(kib)} KiB`
  const mib = kib / 1024
  if (mib < 1024) return `${formatter.format(mib)} MiB`
  return `${formatter.format(mib / 1024)} GiB`
}

function formatReservedUSD(nanoUSD: number, locale: string): string {
  const formatter = new Intl.NumberFormat(locale, {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 4,
    maximumFractionDigits: 4,
  })
  if (nanoUSD > 0 && nanoUSD < 100_000) {
    return `< ${formatter.format(0.0001)}`
  }
  return formatter.format(nanoUSD / 1_000_000_000)
}

export function SystemRuntimePanel() {
  const t = useT()
  const intl = useIntl()
  const { apiClient } = useAppServices()
  const runtimeQuery = useQuery(systemRuntimeQueryOptions(apiClient))
  const initialLoading = useStableLoading(runtimeQuery.isPending && runtimeQuery.data === undefined)
  const runtime = runtimeQuery.data
  const captureDrops = runtime
    ? runtime.debug_capture.dropped_sessions_total +
      runtime.debug_capture.dropped_attempts_total +
      runtime.debug_capture.dropped_budget_total +
      runtime.debug_capture.dropped_queue_full_total +
      runtime.debug_capture.dropped_body_limit_total
    : 0
  const captureHealthy =
    runtime !== undefined &&
    runtime.debug_capture.sweep_failure_total === 0 &&
    runtime.debug_capture.error.length === 0

  const rows =
    runtime === undefined
      ? []
      : [
          {
            term: t('settings.system.runtime.uptime'),
            detail:
              runtime.uptime_seconds < 60
                ? t('settings.system.runtime.uptimeSeconds', {
                    seconds: formatInteger(runtime.uptime_seconds, intl.locale),
                  })
                : formatDuration(
                    runtime.observed_at_ms - runtime.uptime_seconds * 1000,
                    runtime.observed_at_ms,
                    intl.locale,
                  ),
          },
          {
            term: t('settings.system.runtime.gateway'),
            detail: t('settings.system.runtime.gatewaySummary', {
              inFlight: formatInteger(runtime.gateway.in_flight, intl.locale),
              sse: formatInteger(runtime.gateway.active_sse, intl.locale),
              ws: formatInteger(runtime.gateway.active_websocket, intl.locale),
              calls: formatInteger(runtime.gateway.upstream_calls_total, intl.locale),
              retries: formatInteger(runtime.gateway.upstream_retries_total, intl.locale),
            }),
          },
          {
            term: t('settings.system.runtime.accessQuota'),
            detail: t('settings.system.runtime.accessQuotaSummary', {
              inFlight: formatInteger(runtime.access_quota.in_flight, intl.locale),
              requests: formatInteger(runtime.access_quota.reserved_requests, intl.locale),
              reserved: formatReservedUSD(runtime.access_quota.reserved_nano_usd, intl.locale),
              concurrencyRejected: formatInteger(
                runtime.access_quota.concurrency_rejected_total,
                intl.locale,
              ),
              budgetRejected: formatInteger(
                runtime.access_quota.budget_rejected_total,
                intl.locale,
              ),
              overflow: formatInteger(runtime.access_quota.overflow_fault_total, intl.locale),
            }),
          },
          {
            term: t('settings.system.runtime.blockedKeys'),
            detail: (
              <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
                <Badge
                  variant={runtime.blocked_access_keys_count > 0 ? 'warning' : 'neutral'}
                  label={
                    runtime.blocked_access_keys_count > 0
                      ? t('settings.system.runtime.blockedKeysCount', {
                          count: runtime.blocked_access_keys_count,
                        })
                      : t('settings.system.runtime.blockedKeysNone')
                  }
                />
                {runtime.blocked_access_keys_count > 0 && (
                  <RouteLink to={`${pagePath('settings')}?section=credentials`}>
                    {t('settings.system.runtime.manageKeys')}
                  </RouteLink>
                )}
              </Stack>
            ),
          },
          {
            term: t('settings.system.runtime.requestLog'),
            detail: t('settings.system.runtime.requestLogSummary', {
              depth: formatInteger(runtime.request_log.queue_depth, intl.locale),
              capacity: formatInteger(runtime.request_log.queue_capacity, intl.locale),
              enqueued: formatInteger(runtime.request_log.enqueued_total, intl.locale),
              persisted: formatInteger(runtime.request_log.persisted_total, intl.locale),
              dropped: formatInteger(runtime.request_log.dropped_total, intl.locale),
              writeFailures: formatInteger(runtime.request_log.write_failure_total, intl.locale),
              retentionFailures: formatInteger(
                runtime.request_log.retention_delete_failure_total,
                intl.locale,
              ),
            }),
          },
          {
            term: t('settings.system.runtime.checkpoint'),
            detail: (
              <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
                <Badge
                  variant={
                    runtime.request_log.access_quota_checkpoint_degraded ? 'error' : 'success'
                  }
                  label={
                    runtime.request_log.access_quota_checkpoint_degraded
                      ? t('settings.system.runtime.degraded')
                      : t('settings.system.runtime.healthy')
                  }
                />
                <Code color="secondary">
                  {t('settings.system.runtime.checkpointDetail', {
                    failures: formatInteger(
                      runtime.request_log.access_quota_checkpoint_write_failure_total,
                      intl.locale,
                    ),
                  })}
                </Code>
              </Stack>
            ),
          },
          {
            term: t('settings.system.runtime.sqlite'),
            detail: t('settings.system.runtime.sqliteSummary', {
              inUse: formatInteger(runtime.sqlite.in_use, intl.locale),
              max: formatInteger(runtime.sqlite.max_open_connections, intl.locale),
              waits: formatInteger(runtime.sqlite.wait_count, intl.locale),
              waitMs: formatInteger(runtime.sqlite.wait_duration_ms, intl.locale),
            }),
          },
          {
            term: t('settings.system.runtime.debugCapture'),
            detail: (
              <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
                <Badge
                  variant={
                    !captureHealthy
                      ? 'warning'
                      : runtime.debug_capture.enabled
                        ? 'success'
                        : 'neutral'
                  }
                  label={
                    runtime.debug_capture.enabled
                      ? t('settings.system.runtime.enabled')
                      : t('settings.system.runtime.disabled')
                  }
                />
                <Code color="secondary">
                  {t('settings.system.runtime.debugCaptureSummary', {
                    active: formatInteger(runtime.debug_capture.active, intl.locale),
                    completed: formatInteger(runtime.debug_capture.completed, intl.locale),
                    failed: formatInteger(runtime.debug_capture.failed, intl.locale),
                    inFlightBytes: formatBytesCompact(
                      runtime.debug_capture.budget_in_flight_bytes,
                      intl.locale,
                    ),
                    totalBytes: formatBytesCompact(
                      runtime.debug_capture.budget_total_bytes,
                      intl.locale,
                    ),
                    dropped: formatInteger(captureDrops, intl.locale),
                    sweepFailures: formatInteger(
                      runtime.debug_capture.sweep_failure_total,
                      intl.locale,
                    ),
                  })}
                </Code>
              </Stack>
            ),
          },
        ]

  return (
    <Stack as="section" gap={3} paddingBlock={3} aria-labelledby="settings-system-runtime">
      <Divider />
      <Stack direction="horizontal" align="center" justify="between" gap={2}>
        <Text as="h3" type="label" weight="semibold" id="settings-system-runtime">
          {t('settings.system.runtime.title')}
        </Text>
        <Button
          variant="secondary"
          size="sm"
          label={t('settings.system.runtime.refresh')}
          isDisabled={runtimeQuery.isFetching}
          isLoading={runtimeQuery.isFetching}
          onClick={() => void runtimeQuery.refetch()}
          icon={<Icon icon={RefreshCw} size="xsm" />}
        />
      </Stack>

      <VisuallyHidden aria-live="polite">
        {runtime !== undefined && runtimeQuery.isFetching
          ? t('settings.system.runtime.loading')
          : ''}
      </VisuallyHidden>

      {(runtimeQuery.isPending && runtime === undefined) || initialLoading ? (
        <Stack minHeight={220} role="status" aria-label={t('settings.system.runtime.loading')}>
          <Skeleton height={220} radius={2} />
        </Stack>
      ) : runtimeQuery.isError && runtime === undefined ? (
        <Banner
          status="error"
          role="alert"
          title={t('settings.system.runtime.loadFailed')}
          endContent={
            <Button
              variant="secondary"
              size="sm"
              label={t('common.retry')}
              onClick={() => void runtimeQuery.refetch()}
            />
          }
        />
      ) : runtime !== undefined ? (
        <Stack gap={2}>
          {runtimeQuery.isError && (
            <Banner
              status="warning"
              role="status"
              title={t('settings.system.runtime.stale')}
              endContent={
                <Button
                  variant="secondary"
                  size="sm"
                  label={t('common.retry')}
                  onClick={() => void runtimeQuery.refetch()}
                />
              }
            />
          )}
          <Stack gap={0}>
            {rows.map((row, index, list) => (
              <Stack key={row.term} gap={0}>
                <Stack direction="horizontal" align="center" wrap="wrap" gap={4} paddingBlock={2}>
                  <Stack width={150}>
                    <Text as="span" type="supporting" color="secondary" weight="semibold">
                      {row.term}
                    </Text>
                  </Stack>
                  <StackItem size="fill">
                    <Text as="div" type="supporting" color="secondary">
                      {typeof row.detail === 'string' ? (
                        <Code color="secondary">{row.detail}</Code>
                      ) : (
                        row.detail
                      )}
                    </Text>
                  </StackItem>
                </Stack>
                {index < list.length - 1 && <Divider />}
              </Stack>
            ))}
          </Stack>
        </Stack>
      ) : null}
    </Stack>
  )
}
