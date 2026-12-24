import * as stylex from '@stylexjs/stylex'
import { Button, Icon, Heading, VStack, HStack, Stack, Text } from '@astryxdesign/core'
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
    flexDirection: 'row',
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
    borderRadius: 'var(--radius-full)',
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
type Translate = ReturnType<typeof useT>
type RecordIntl = ReturnType<typeof useIntl>

function deriveCredentialPresentation(
  item: CredentialItemDto | null,
  expanded: boolean,
  t: Translate,
) {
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
  return { status, variant, canRestore, category, detail, hasFailure, hasDetails, open }
}

interface CredentialHeaderProps {
  item: CredentialItemDto | null
  t: Translate
  intl: RecordIntl
  presentation: ReturnType<typeof deriveCredentialPresentation>
  busy: boolean
  detailsId: string
  action: ReactNode
  onToggleDetails: () => void
  onRestore: (item: CredentialItemDto) => void
}

function CredentialStatusTag({
  presentation,
  t,
}: {
  presentation: ReturnType<typeof deriveCredentialPresentation>
  t: Translate
}) {
  const { status, variant } = presentation
  return (
    <Text
      as="span"
      type="inherit"
      xstyle={[
        styles.tag,
        styles.status,
        variant === 'success' && styles.success,
        variant === 'warning' && styles.warning,
        variant === 'error' && styles.danger,
      ]}
    >
      <Stack as="span" xstyle={styles.dot} aria-hidden="true" />
      {status ? t(`group.credentials.effective.${status}`) : t('group.credentials.notConfigured')}
    </Text>
  )
}

function CredentialIdentity({
  item,
  presentation,
  t,
}: {
  item: CredentialItemDto | null
  presentation: ReturnType<typeof deriveCredentialPresentation>
  t: Translate
}) {
  const { hasFailure, open, category } = presentation
  return (
    <HStack xstyle={styles.identity}>
      <Heading level={2} id="group-credentials-heading" xstyle={styles.heading}>
        {t('group.credentials.apiKeysTitle')}
      </Heading>
      <CredentialStatusTag presentation={presentation} t={t} />
      {item ? (
        <>
          <Text as="span" type="inherit" xstyle={[styles.tag, styles.mask]}>
            <Icon icon={Lock} size="xsm" />
            {item.mask || t('group.credentials.encrypted')}
          </Text>
          {hasFailure && !open && (
            <Text as="span" type="inherit" xstyle={styles.tag}>
              {t('group.credentials.failurePreview', { category: category ?? '' })}
            </Text>
          )}
        </>
      ) : (
        <Text as="span" type="inherit" xstyle={styles.muted}>
          {t('group.credentials.emptyDescription')}
        </Text>
      )}
    </HStack>
  )
}

function CredentialStats({
  item,
  intl,
  t,
}: {
  item: CredentialItemDto
  intl: RecordIntl
  t: Translate
}) {
  return (
    <HStack xstyle={styles.stats}>
      <Text as="span" type="inherit" xstyle={styles.stat}>
        <Text as="span" type="inherit" xstyle={styles.muted}>
          {t('group.credentials.successCount')}
        </Text>
        <strong {...stylex.props(styles.value)}>
          {intl.formatNumber(item.recent_success_count)}
        </strong>
      </Text>
      <Text as="span" type="inherit" xstyle={[styles.stat, styles.divider]}>
        <Text as="span" type="inherit" xstyle={styles.muted}>
          {t('group.credentials.detailsConsecutive')}
        </Text>
        <strong
          {...stylex.props(styles.value, item.consecutive_failure_count > 0 && styles.warningText)}
        >
          {intl.formatNumber(item.consecutive_failure_count)}
        </strong>
      </Text>
    </HStack>
  )
}

function CredentialControls({
  item,
  presentation,
  intl,
  busy,
  detailsId,
  action,
  onToggleDetails,
  onRestore,
  t,
}: {
  item: CredentialItemDto | null
  presentation: ReturnType<typeof deriveCredentialPresentation>
  intl: RecordIntl
  busy: boolean
  detailsId: string
  action: ReactNode
  onToggleDetails: () => void
  onRestore: (item: CredentialItemDto) => void
  t: Translate
}) {
  const { canRestore, hasDetails, open } = presentation
  return (
    <HStack xstyle={styles.controls}>
      {item && <CredentialStats item={item} intl={intl} t={t} />}
      {item && canRestore && (
        <Button
          variant="ghost"
          size="sm"
          label={t('group.credentials.restore')}
          isDisabled={busy}
          icon={<Icon icon={RotateCcw} size="sm" />}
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
          icon={open ? <Icon icon={ChevronUp} size="sm" /> : <Icon icon={ChevronDown} size="sm" />}
          onClick={onToggleDetails}
        />
      )}
    </HStack>
  )
}

function CredentialHeader({
  item,
  t,
  intl,
  presentation,
  busy,
  detailsId,
  action,
  onToggleDetails,
  onRestore,
}: CredentialHeaderProps) {
  return (
    <VStack as="header" xstyle={styles.header}>
      <CredentialIdentity item={item} presentation={presentation} t={t} />
      <CredentialControls
        item={item}
        presentation={presentation}
        intl={intl}
        busy={busy}
        detailsId={detailsId}
        action={action}
        onToggleDetails={onToggleDetails}
        onRestore={onRestore}
        t={t}
      />
    </VStack>
  )
}

interface CredentialDetailsProps {
  item: CredentialItemDto
  t: Translate
  intl: RecordIntl
  presentation: ReturnType<typeof deriveCredentialPresentation>
  detailsId: string
}

function CredentialDetails({ item, t, intl, presentation, detailsId }: CredentialDetailsProps) {
  const { status, category, detail, hasFailure } = presentation
  return (
    <dl id={detailsId} {...stylex.props(styles.details)}>
      <Stack xstyle={styles.pair}>
        <dt {...stylex.props(styles.muted)}>{t('group.credentials.detailsFailure')}</dt>
        <dd {...stylex.props(styles.detailValue)}>
          <HStack xstyle={styles.category}>
            <Text as="span" type="inherit" xstyle={[styles.tag, hasFailure && styles.warning]}>
              {category}
            </Text>
            {hasFailure && item.last_status_code !== null && (
              <Text as="span" type="inherit" xstyle={styles.muted}>
                HTTP {item.last_status_code}
              </Text>
            )}
          </HStack>
          {detail && (
            <HStack xstyle={styles.failure}>
              <code {...stylex.props(styles.code)}>{detail}</code>
              <CopyButton
                value={detail}
                label={t('common.copy')}
                successLabel={t('common.copied')}
                failureLabel={t('common.copyFailed')}
              />
            </HStack>
          )}
        </dd>
      </Stack>
      <Stack xstyle={[styles.pair, styles.detailDivider]}>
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
      </Stack>
      <Stack xstyle={[styles.pair, styles.detailDivider]}>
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
      </Stack>
    </dl>
  )
}

export function GroupCredentialRecord({
  item,
  busy,
  onRestore,
  action,
}: {
  item: CredentialItemDto | null
  busy: boolean
  onRestore: (item: CredentialItemDto) => void
  action: ReactNode
}) {
  const t = useT()
  const intl = useIntl()
  const detailsId = useId()
  const [expanded, setExpanded] = useState(false)
  const presentation = deriveCredentialPresentation(item, expanded, t)
  return (
    <>
      <CredentialHeader
        item={item}
        t={t}
        intl={intl}
        presentation={presentation}
        busy={busy}
        detailsId={detailsId}
        action={action}
        onToggleDetails={() => setExpanded(!expanded)}
        onRestore={onRestore}
      />
      {item && presentation.open && (
        <CredentialDetails
          item={item}
          t={t}
          intl={intl}
          presentation={presentation}
          detailsId={detailsId}
        />
      )}
    </>
  )
}
