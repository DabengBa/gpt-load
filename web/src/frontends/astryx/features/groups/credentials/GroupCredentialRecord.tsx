import * as stylex from '@stylexjs/stylex'
import { Button } from '@astryxdesign/core'
import { ChevronDown, ChevronUp, Lock, RotateCcw } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { useIntl } from 'react-intl'

import type { CredentialItemDto } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'
import { formatLocalInstant } from '@shared/lib/format'
import { presentCredentialFailureCategory } from '@shared/domain/groups/credentials/credential-failure-presenter'

import { useT } from '../../../app/i18n'
import { CopyButton } from '../../../components/CopyButton'
import { credentialStatusBadgeVariant } from '../credential-status'

const narrow = '@media (max-width: 700px)'

const styles = stylex.create({
  header: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    minHeight: '56px',
    gap: '8px 16px',
    paddingBlock: '8px',
  },
  identity: { display: 'flex', minWidth: 0, alignItems: 'center', flexWrap: 'wrap', gap: '8px' },
  heading: { margin: 0, fontSize: 'var(--text-body)', fontWeight: 650 },
  tag: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '6px',
    minWidth: 0,
    maxWidth: '100%',
    borderRadius: 'var(--radius-tag)',
    padding: '3px 8px',
    backgroundColor: 'var(--color-neutral-bg)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    overflowWrap: 'anywhere',
  },
  status: { fontWeight: 650 },
  success: { color: 'var(--color-success)', backgroundColor: 'var(--color-success-bg)' },
  warning: { color: 'var(--color-warning)', backgroundColor: 'var(--color-warning-bg)' },
  danger: { color: 'var(--color-danger)', backgroundColor: 'var(--color-danger-bg)' },
  dot: {
    borderRadius: '50%',
    width: '6px',
    height: '6px',
    flexShrink: 0,
    backgroundColor: 'currentColor',
  },
  mask: { fontFamily: 'var(--font-mono)', backgroundColor: 'var(--color-surface-sunken)' },
  muted: { color: 'var(--color-text-muted)', fontSize: 'var(--text-sm)' },
  controls: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: '8px',
    marginInlineStart: 'auto',
  },
  stats: {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: '12px',
    fontVariantNumeric: 'tabular-nums',
  },
  stat: { display: 'inline-flex', gap: '6px', alignItems: 'baseline' },
  divider: {
    borderInlineStartWidth: '1px',
    borderInlineStartStyle: 'solid',
    borderInlineStartColor: 'var(--color-border-subtle)',
    paddingInlineStart: '12px',
  },
  value: { color: 'var(--color-text)', fontWeight: 650 },
  warningText: { color: 'var(--color-warning)' },
  details: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 3fr) minmax(0, 1.25fr) minmax(0, .8fr)',
      [narrow]: 'minmax(0, 1fr)',
    },
    alignItems: 'start',
    gap: '12px',
    margin: 0,
    padding: 'var(--space-3)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    fontVariantNumeric: 'tabular-nums',
  },
  pair: { display: 'grid', minWidth: 0, gap: '4px' },
  detailDivider: {
    borderInlineStartWidth: { default: '1px', [narrow]: 0 },
    borderInlineStartStyle: 'solid',
    borderInlineStartColor: 'var(--color-border-subtle)',
    paddingInlineStart: { default: '12px', [narrow]: 0 },
  },
  detailValue: { margin: 0, minWidth: 0, overflowWrap: 'anywhere', fontSize: 'var(--text-sm)' },
  category: { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '4px 8px' },
  failure: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: '8px',
    marginTop: '6px',
    padding: '4px 8px',
    borderRadius: 'var(--radius-control)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
  },
  code: { minWidth: 0, fontFamily: 'var(--font-mono)', overflowWrap: 'anywhere' },
})

export function GroupCredentialRecord({
  item,
  busy,
  onRestore,
  action,
}: {
  item: CredentialItemDto | null
  busy: boolean
  onRestore(item: CredentialItemDto): void
  action: ReactNode
}) {
  const t = useT()
  const intl = useIntl()
  const detailsId = useId()
  const [expanded, setExpanded] = useState(false)
  const status = item?.effective_status
  const variant = status && credentialStatusBadgeVariant(status)
  const canRestore = status === 'cooldown' || status === 'blacklisted'
  const category =
    item &&
    presentCredentialFailureCategory((key) => t(key as MessageId), item.last_failure_category)
  const summary = item?.last_failure_summary?.trim()
  const detail =
    summary && summary.toLocaleLowerCase() !== category?.trim().toLocaleLowerCase()
      ? summary
      : undefined
  const hasFailure =
    item &&
    (item.last_failure_category !== 'ok' ||
      !!summary ||
      item.recent_failure_count > 0 ||
      item.consecutive_failure_count > 0)
  const hasDetails = !!item && (hasFailure || canRestore)
  const open = hasDetails && expanded

  return (
    <>
      <header {...stylex.props(styles.header)}>
        <div {...stylex.props(styles.identity)}>
          <h2 id="group-credentials-heading" {...stylex.props(styles.heading)}>
            {t('group.credentials.apiKeysTitle')}
          </h2>
          <span
            {...stylex.props(
              styles.tag,
              styles.status,
              variant === 'success' && styles.success,
              variant === 'warning' && styles.warning,
              variant === 'error' && styles.danger,
            )}
          >
            <span {...stylex.props(styles.dot)} aria-hidden="true" />
            {status
              ? t(`group.credentials.effective.${status}`)
              : t('group.credentials.notConfigured')}
          </span>
          {item ? (
            <>
              <span {...stylex.props(styles.tag, styles.mask)}>
                <Lock size={13} aria-hidden="true" />
                {item.mask || t('group.credentials.encrypted')}
              </span>
              {hasFailure && !open && (
                <span {...stylex.props(styles.tag)}>
                  {t('group.credentials.failurePreview', { category: category ?? '' })}
                </span>
              )}
            </>
          ) : (
            <span {...stylex.props(styles.muted)}>{t('group.credentials.emptyDescription')}</span>
          )}
        </div>
        <div {...stylex.props(styles.controls)}>
          {item && (
            <div {...stylex.props(styles.stats)}>
              <span {...stylex.props(styles.stat)}>
                <span {...stylex.props(styles.muted)}>{t('group.credentials.successCount')}</span>
                <strong {...stylex.props(styles.value)}>
                  {intl.formatNumber(item.recent_success_count)}
                </strong>
              </span>
              <span {...stylex.props(styles.stat, styles.divider)}>
                <span {...stylex.props(styles.muted)}>
                  {t('group.credentials.detailsConsecutive')}
                </span>
                <strong
                  {...stylex.props(
                    styles.value,
                    item.consecutive_failure_count > 0 && styles.warningText,
                  )}
                >
                  {intl.formatNumber(item.consecutive_failure_count)}
                </strong>
              </span>
            </div>
          )}
          {item && canRestore && (
            <Button
              variant="ghost"
              size="sm"
              label={t('group.credentials.restore')}
              isDisabled={busy}
              icon={<RotateCcw size={15} aria-hidden="true" />}
              onClick={() => onRestore(item)}
            />
          )}
          {action}
          {hasDetails && (
            <Button
              variant={open ? 'secondary' : 'ghost'}
              size="sm"
              label={t(open ? 'group.credentials.hideDetails' : 'group.credentials.showDetails')}
              aria-expanded={open}
              aria-controls={open ? detailsId : undefined}
              icon={
                open ? (
                  <ChevronUp size={14} aria-hidden="true" />
                ) : (
                  <ChevronDown size={14} aria-hidden="true" />
                )
              }
              onClick={() => setExpanded(!expanded)}
            />
          )}
        </div>
      </header>
      {item && open && (
        <dl id={detailsId} {...stylex.props(styles.details)}>
          <div {...stylex.props(styles.pair)}>
            <dt {...stylex.props(styles.muted)}>{t('group.credentials.detailsFailure')}</dt>
            <dd {...stylex.props(styles.detailValue)}>
              <div {...stylex.props(styles.category)}>
                <span {...stylex.props(styles.tag, hasFailure && styles.warning)}>{category}</span>
                {hasFailure && item.last_status_code !== null && (
                  <span {...stylex.props(styles.muted)}>HTTP {item.last_status_code}</span>
                )}
              </div>
              {detail && (
                <div {...stylex.props(styles.failure)}>
                  <code {...stylex.props(styles.code)}>{detail}</code>
                  <CopyButton
                    value={detail}
                    label={t('common.copy')}
                    successLabel={t('common.copied')}
                    failureLabel={t('common.copyFailed')}
                  />
                </div>
              )}
            </dd>
          </div>
          <div {...stylex.props(styles.pair, styles.detailDivider)}>
            <dt {...stylex.props(styles.muted)}>{t('group.credentials.detailsRecovery')}</dt>
            <dd {...stylex.props(styles.detailValue)}>
              {status === 'disabled'
                ? t('group.credentials.recovery.groupDisabled')
                : item.recovery.at_ms
                  ? t('group.credentials.recovery.at', {
                      time: formatLocalInstant(item.recovery.at_ms, intl.locale),
                    })
                  : t(`group.credentials.recovery.${item.recovery.mode}`)}
            </dd>
          </div>
          <div {...stylex.props(styles.pair, styles.detailDivider)}>
            <dt {...stylex.props(styles.muted)}>{t('group.credentials.detailsConsecutive')}</dt>
            <dd
              {...stylex.props(
                styles.detailValue,
                styles.value,
                item.consecutive_failure_count > 0 && styles.warningText,
              )}
            >
              {intl.formatNumber(item.consecutive_failure_count)}
            </dd>
          </div>
        </dl>
      )}
    </>
  )
}
