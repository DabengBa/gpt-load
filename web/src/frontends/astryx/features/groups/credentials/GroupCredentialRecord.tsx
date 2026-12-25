import {
  Badge,
  Button,
  Card,
  Code,
  Divider,
  Grid,
  Heading,
  HStack,
  Icon,
  StatusDot,
  Text,
  VStack,
} from '@astryxdesign/core'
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
  const badgeVariant =
    variant === 'success' || variant === 'warning' || variant === 'error' ? variant : 'neutral'
  const label = status
    ? t(`group.credentials.effective.${status}`)
    : t('group.credentials.notConfigured')
  return (
    <Badge
      variant={badgeVariant}
      icon={<StatusDot variant={badgeVariant} label={label} aria-hidden="true" />}
      label={label}
    />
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
    <HStack align="center" wrap="wrap" gap={2}>
      <Heading level={2} id="group-credentials-heading">
        {t('group.credentials.apiKeysTitle')}
      </Heading>
      <CredentialStatusTag presentation={presentation} t={t} />
      {item ? (
        <>
          <Badge
            variant="neutral"
            icon={<Icon icon={Lock} size="xsm" />}
            label={item.mask || t('group.credentials.encrypted')}
          />
          {hasFailure && !open && (
            <Badge
              variant="neutral"
              label={t('group.credentials.failurePreview', { category: category ?? '' })}
            />
          )}
        </>
      ) : (
        <Text as="span" type="supporting" color="secondary">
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
    <HStack align="center" wrap="wrap" gap={3}>
      <HStack as="span" align="center" gap={1.5}>
        <Text as="span" type="supporting" color="secondary">
          {t('group.credentials.successCount')}
        </Text>
        <Text as="span" weight="semibold">
          {intl.formatNumber(item.recent_success_count)}
        </Text>
      </HStack>
      <Divider orientation="vertical" />
      <HStack as="span" align="center" gap={1.5}>
        <Text as="span" type="supporting" color="secondary">
          {t('group.credentials.detailsConsecutive')}
        </Text>
        <Text as="span" weight="semibold" color={item.consecutive_failure_count > 0 ? 'accent' : 'primary'}>
          {intl.formatNumber(item.consecutive_failure_count)}
        </Text>
      </HStack>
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
    <HStack align="center" wrap="wrap" gap={2}>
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
    <HStack as="header" align="center" justify="between" wrap="wrap" gap={3} paddingBlock={2}>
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
    </HStack>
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
    <Card variant="muted" padding={3}>
      <Grid columns={{ minWidth: 200, max: 3 }} gap={3} id={detailsId}>
        <VStack gap={1}>
          <Text as="span" type="supporting" color="secondary">
            {t('group.credentials.detailsFailure')}
          </Text>
          <HStack align="center" wrap="wrap" gap={2}>
            <Badge variant={hasFailure ? 'warning' : 'neutral'} label={category ?? ''} />
            {hasFailure && item.last_status_code !== null && (
              <Text as="span" type="supporting" color="secondary">
                HTTP {item.last_status_code}
              </Text>
            )}
          </HStack>
          {detail && (
            <Card padding={2}>
              <HStack align="center" justify="between" gap={2}>
                <Code>{detail}</Code>
                <CopyButton
                  value={detail}
                  label={t('common.copy')}
                  successLabel={t('common.copied')}
                  failureLabel={t('common.copyFailed')}
                />
              </HStack>
            </Card>
          )}
        </VStack>
        <VStack gap={1}>
          <Text as="span" type="supporting" color="secondary">
            {t('group.credentials.detailsRecovery')}
          </Text>
          <Text as="span" type="supporting">
            {status === 'disabled'
              ? t('group.credentials.recovery.groupDisabled')
              : item.recovery.at_ms
                ? t('group.credentials.recovery.at', {
                    time: formatLocalInstant(item.recovery.at_ms, intl.locale),
                  })
                : t(`group.credentials.recovery.${item.recovery.mode}`)}
          </Text>
        </VStack>
        <VStack gap={1}>
          <Text as="span" type="supporting" color="secondary">
            {t('group.credentials.detailsConsecutive')}
          </Text>
          <Text
            as="span"
            type="supporting"
            weight="semibold"
            color={item.consecutive_failure_count > 0 ? 'accent' : 'primary'}
          >
            {intl.formatNumber(item.consecutive_failure_count)}
          </Text>
        </VStack>
      </Grid>
    </Card>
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
    <VStack gap={2}>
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
    </VStack>
  )
}
