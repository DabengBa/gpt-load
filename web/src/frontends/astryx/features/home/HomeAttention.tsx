import { Text } from '@astryxdesign/core'
import { Heading } from '@astryxdesign/core/Heading'
import { Icon } from '@astryxdesign/core/Icon'
import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
import * as stylex from '@stylexjs/stylex'
import { CircleAlert } from 'lucide-react'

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

const styles = stylex.create({
  section: {
    display: 'flex',
    flexDirection: 'column',
    gap: 6,
    paddingTop: 14,
  },
  srOnly: {
    position: 'absolute',
    width: 1,
    height: 1,
    overflow: 'hidden',
    clipPath: 'inset(50%)',
    whiteSpace: 'nowrap',
  },
  row: {
    display: 'flex',
    alignItems: 'center',
    gap: 9,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'transparent',
    borderRadius: 'var(--radius-control)',
    paddingTop: 8,
    paddingBottom: 8,
    paddingInline: 11,
    fontSize: 'var(--text-meta)',
    color: 'inherit',
    textDecoration: 'none',
    transitionProperty: 'border-color, background-color',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
  },
  rowDanger: {
    borderColor: {
      default: 'color-mix(in srgb, var(--color-danger) 30%, var(--color-border-subtle))',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-danger)' },
    },
    backgroundColor: 'var(--color-danger-bg)',
    color: 'var(--color-danger)',
  },
  rowWarning: {
    borderColor: {
      default: 'color-mix(in srgb, var(--color-warning) 36%, var(--color-border-subtle))',
      ':hover': 'var(--color-warning)',
    },
    backgroundColor: 'var(--color-warning-bg)',
    color: 'var(--color-warning)',
  },
  icon: {
    flex: 'none',
  },
  detail: {
    display: 'inline-flex',
    alignItems: 'baseline',
    flexWrap: 'wrap',
    gap: 5,
    minWidth: 0,
  },
  go: {
    marginLeft: 'auto',
    fontWeight: 650,
    whiteSpace: 'nowrap',
  },
})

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
    <section {...stylex.props(styles.section)} aria-labelledby="home-attention-title">
      <Heading level={2} id="home-attention-title" xstyle={styles.srOnly}>
        {t('home.ledger.attention.title')}
      </Heading>
      {runtimeItems.map((item) => (
        <RouteLink
          key={`runtime-${item.kind}`}
          to={runtimeItemHref(item)}
          {...stylex.props(
            styles.row,
            item.tone === 'warning' ? styles.rowWarning : styles.rowDanger,
          )}
        >
          <Icon icon={CircleAlert} xstyle={styles.icon} size="sm" />
          <Text as="span" type="inherit">{runtimeItemText(t, item)}</Text>
          <Text as="span" type="inherit" xstyle={styles.go} aria-hidden="true">
            {t('home.ledger.attention.inspect')} →
          </Text>
        </RouteLink>
      ))}
      {overflowing ? (
        <RouteLink to={pagePath('groups')} {...stylex.props(styles.row, styles.rowDanger)}>
          <Icon icon={CircleAlert} xstyle={styles.icon} size="sm" />
          <Text as="span" type="inherit">{t('home.ledger.attention.summary', { count: total })}</Text>
          <Text as="span" type="inherit" xstyle={styles.go} aria-hidden="true">
            {t('home.ledger.attention.action')} →
          </Text>
        </RouteLink>
      ) : (
        items.map((item) => (
          <RouteLink
            key={`${item.kind}-${item.groupID}`}
            to={itemHref(item)}
            {...stylex.props(styles.row, styles.rowDanger)}
          >
            <Icon icon={CircleAlert} xstyle={styles.icon} size="sm" />
            {item.kind === 'blacklisted' && (
              <Text as="span" type="inherit">
                {t('home.ledger.attention.blacklisted', {
                  group: item.groupName,
                  count: item.value,
                })}
              </Text>
            )}
            {item.kind === 'billing' && (
              <Text as="span" type="inherit" xstyle={styles.detail}>
                {t('home.ledger.attention.billing', {
                  group: item.groupName,
                  count: item.value,
                })}
                {item.cooldownUntilMS !== undefined && (
                  <RelativeInstant instant={item.cooldownUntilMS} emptyLabel="" />
                )}
              </Text>
            )}
            <Text as="span" type="inherit" xstyle={styles.go} aria-hidden="true">
              {t('home.ledger.attention.action')} →
            </Text>
          </RouteLink>
        ))
      )}
    </section>
  )
}
