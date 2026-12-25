import { Banner, Heading, Stack, Text, VisuallyHidden } from '@astryxdesign/core'

import type { RuntimeHealthDto } from '@shared/control/resources/health'
import {
  attentionRowLimit,
  attentionTotal,
  collectAttentionItems,
  collectRuntimeAttentionItems,
  type AttentionItem,
  type RuntimeAttentionItem,
} from '@shared/domain/home/attention'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { RelativeInstant } from '../../components/RelativeInstant'

function itemHref(item: AttentionItem): string {
  return `${pagePath('groups')}/${item.groupID}?tab=credentials`
}

function runtimeItemHref(item: RuntimeAttentionItem): string {
  return item.kind === 'blocked_access_keys'
    ? `${pagePath('settings')}?section=credentials`
    : `${pagePath('settings')}?section=system`
}

function runtimeItemText(t: ReturnType<typeof useT>, item: RuntimeAttentionItem): string {
  switch (item.kind) {
    case 'checkpoint_degraded':
      return t('home.ledger.attention.checkpointDegraded', { count: item.count })
    case 'request_log_dropped':
      return t('home.ledger.attention.requestLogDropped', { count: item.count })
    case 'request_log_write_failed':
      return t('home.ledger.attention.requestLogWriteFailed', { count: item.count })
    case 'debug_capture_error':
      return item.count === 0
        ? t('home.ledger.attention.debugCaptureErrorNoCount')
        : t('home.ledger.attention.debugCaptureError', { count: item.count })
    case 'blocked_access_keys':
      return t('home.ledger.attention.blockedAccessKeys', { count: item.count })
  }
}

// Conditional block: nothing actionable means no section at all — no heading,
// no border, no "all good" strip (classic HomeAttention).
export function HomeAttention({ health }: { health: RuntimeHealthDto | null }) {
  const t = useT()

  const runtimeItems = collectRuntimeAttentionItems(health)
  const items =
    health === null
      ? []
      : collectAttentionItems(health.blacklisted_credentials, health.cooldown_credentials)
  if (runtimeItems.length === 0 && items.length === 0) return null

  const overflowing = items.length > attentionRowLimit
  const total = attentionTotal(items)

  return (
    <Stack as="section" direction="vertical" gap={2} aria-labelledby="home-attention-title">
      <VisuallyHidden>
        <Heading level={2} id="home-attention-title">
          {t('home.ledger.attention.title')}
        </Heading>
      </VisuallyHidden>
      {runtimeItems.map((item) => (
        <Banner
          key={`runtime-${item.kind}`}
          status={item.tone === 'warning' ? 'warning' : 'error'}
          title={<RouteLink to={runtimeItemHref(item)}>{runtimeItemText(t, item)}</RouteLink>}
          endContent={
            <RouteLink to={runtimeItemHref(item)} aria-hidden="true" tabIndex={-1}>
              {t('home.ledger.attention.inspect')} →
            </RouteLink>
          }
        />
      ))}
      {overflowing ? (
        <Banner
          status="error"
          title={
            <RouteLink to={pagePath('groups')}>
              {t('home.ledger.attention.summary', { count: total })}
            </RouteLink>
          }
          endContent={
            <RouteLink to={pagePath('groups')} aria-hidden="true" tabIndex={-1}>
              {t('home.ledger.attention.action')} →
            </RouteLink>
          }
        />
      ) : (
        items.map((item) => (
          <Banner
            key={`${item.kind}-${item.groupID}`}
            status="error"
            title={
              <RouteLink to={itemHref(item)}>
                {item.kind === 'blacklisted' && (
                  <Text as="span" type="inherit">
                    {t('home.ledger.attention.blacklisted', {
                      group: item.groupName,
                      count: item.value,
                    })}
                  </Text>
                )}
                {item.kind === 'billing' && (
                  <Text as="span" type="inherit">
                    {t('home.ledger.attention.billing', {
                      group: item.groupName,
                      count: item.value,
                    })}
                    {item.cooldownUntilMS !== undefined && (
                      <>
                        {' '}
                        <RelativeInstant instant={item.cooldownUntilMS} emptyLabel="" />
                      </>
                    )}
                  </Text>
                )}
              </RouteLink>
            }
            endContent={
              <RouteLink to={itemHref(item)} aria-hidden="true" tabIndex={-1}>
                {t('home.ledger.attention.action')} →
              </RouteLink>
            }
          />
        ))
      )}
    </Stack>
  )
}
