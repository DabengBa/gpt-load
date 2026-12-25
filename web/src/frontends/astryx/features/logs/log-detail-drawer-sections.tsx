import {
  Badge,
  Banner,
  Button,
  Card,
  Code,
  Collapsible,
  Divider,
  Grid,
  Heading,
  HStack,
  Icon,
  Skeleton,
  Stack,
  Text,
  Tooltip,
  VisuallyHidden,
  VStack,
} from '@astryxdesign/core'
import { RefreshCw } from 'lucide-react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type {
  RequestLogAttemptDto,
  RequestLogDetailDto,
} from '@shared/control/resources/request-logs'
import { formatCompactLogTokenCount, formatLogTokenCount } from '@shared/domain/monitor/log-format'
import type { MessageId } from '@shared/i18n/message-ids'

import { CopyButton } from '../../components/CopyButton'
import { AttemptChain } from './log-detail-attempts'
import { PricingModeIndicator } from './PricingModeIndicator'
import { LogRouteIdentity } from './LogRouteIdentity'
import { badgeIcons, badgeVariants, statusTone } from './log-detail-drawer-model'
import { CredentialCopyChip, LogInstant, OverflowTip } from './log-detail-drawer-parts'
import type { LogDetailCost } from './log-detail-cost'
import type { LogDetailLabels } from './log-detail-labels'
import { LogDetailSummary } from './log-detail-summary'

type T = (id: MessageId, values?: Record<string, string | number>) => string

export function DrawerSkeleton({ initialLoading, t }: { initialLoading: boolean; t: T }) {
  return (
    <VStack
      as="section"
      data-testid="skeleton-surface"
      data-variant="detail"
      gap={4}
      paddingBlock={4}
      role={initialLoading ? 'status' : undefined}
      aria-label={initialLoading ? t('monitor.logs.drawer.loading') : undefined}
      aria-busy={initialLoading ? true : undefined}
      aria-hidden={initialLoading ? undefined : true}
      hidden={!initialLoading}
    >
      <VisuallyHidden>{t('monitor.logs.drawer.loading')}</VisuallyHidden>
      <Skeleton width="46%" height={32} radius={2} aria-hidden="true" />
      <Skeleton height={72} radius={2} aria-hidden="true" />
      <Skeleton height={50} radius={2} aria-hidden="true" />
      <Skeleton height={132} radius={2} aria-hidden="true" />
      <Skeleton height={132} radius={2} aria-hidden="true" />
      <Skeleton height={132} radius={2} aria-hidden="true" />
    </VStack>
  )
}

export function DrawerError({ t, onRetry }: { t: T; onRetry: () => void }) {
  return (
    <Stack role="alert" paddingBlock={4}>
      <Banner
        status="error"
        title={t('monitor.logs.drawer.loadFailed')}
        endContent={
          <Button
            type="button"
            variant="ghost"
            size="sm"
            label={t('common.retry')}
            icon={<Icon icon={RefreshCw} size="sm" />}
            onClick={onRetry}
          />
        }
      />
    </Stack>
  )
}

export function DrawerHeader({ log, t }: { log: RequestLogDetailDto; t: T }) {
  return (
    <VStack as="header" gap={2} paddingBlock={4}>
      <HStack align="center" justify="between" wrap="wrap" gap={2}>
        <Badge
          variant={badgeVariants[statusTone(log.status)]}
          icon={(() => {
            const StatusIcon = badgeIcons[statusTone(log.status)]
            return <StatusIcon size={12} aria-hidden="true" />
          })()}
          label={`${t(`monitor.logs.status.${log.status}` as MessageId)}${
            log.status !== 'success' && log.status_code ? ` · ${log.status_code}` : ''
          }`}
        />
        <Text as="span" type="code" color="secondary">
          <LogInstant instant={log.completed_at_ms} />
        </Text>
      </HStack>
      <HStack align="center" gap={1.5} wrap="wrap">
        <OverflowTip content={log.request_id}>{log.request_id}</OverflowTip>
        <CopyButton
          value={log.request_id}
          label={t('monitor.logs.drawer.copyRequestId')}
          successLabel={t('common.copied')}
          failureLabel={t('common.copyFailed')}
        />
      </HStack>
    </VStack>
  )
}

export function DrawerSummary({
  log,
  selfScoped,
  keyReasonText,
  keyReasonLabel,
  keyReasonCode,
  requestErrorCode,
  errorMessageExpanded,
  setErrorMessageExpanded,
}: {
  log: RequestLogDetailDto
  selfScoped: boolean
  keyReasonText: string
  keyReasonLabel: string
  keyReasonCode: string
  requestErrorCode: string
  errorMessageExpanded: boolean
  setErrorMessageExpanded: (value: boolean | ((v: boolean) => boolean)) => void
}) {
  return (
    <LogDetailSummary
      {...{
        log,
        selfScoped,
        keyReasonText,
        keyReasonLabel,
        keyReasonCode,
        requestErrorCode,
        errorMessageExpanded,
        setErrorMessageExpanded,
      }}
    />
  )
}

export interface DrawerFinalProps {
  log: RequestLogDetailDto
  open: boolean
  requestId: string | undefined
  providerUrls: Record<number, string> | undefined
  t: T
  finalGroupName: string | null
  finalChannel: ChannelDto | null
  groupDeleted: (id: number | null) => boolean
  groupResolved: (id: number | null) => boolean
  revealsCredential: boolean
  resolveCredentialCopyValue: () => Promise<string>
  finalAttempt: RequestLogAttemptDto | null
  labels: LogDetailLabels
}

function DrawerFinalRoute({
  log,
  open,
  requestId,
  providerUrls,
  t,
  finalGroupName,
  finalChannel,
  groupDeleted,
  groupResolved,
  revealsCredential,
  resolveCredentialCopyValue,
}: {
  log: RequestLogDetailDto
  open: boolean
  requestId: string | undefined
  providerUrls: Record<number, string> | undefined
  t: T
  finalGroupName: string | null
  finalChannel: ChannelDto | null
  groupDeleted: (id: number | null) => boolean
  groupResolved: (id: number | null) => boolean
  revealsCredential: boolean
  resolveCredentialCopyValue: () => Promise<string>
}) {
  return (
    <VStack gap={0.5}>
      <Text as="span" type="label" color="secondary">
        {t('monitor.logs.drawer.routeIdentity')}
      </Text>
      <HStack align="center" wrap="wrap" gap={1.5}>
        <LogRouteIdentity
          groupId={log.group_id}
          groupName={finalGroupName}
          groupDeleted={groupDeleted(log.group_id)}
          groupResolved={groupResolved(log.group_id)}
          providerUrl={log.group_id === null ? null : (providerUrls?.[log.group_id] ?? null)}
          channelId={log.channel_id}
          channel={finalChannel}
          credentialId={log.credential_id}
          credentialName={log.credential_name}
          credentialDeleted={log.credential_id !== null && log.credential_name === ''}
          appearance="plain"
        />
        {open && log.credential_name !== '' && (
          <CredentialCopyChip
            key={`${requestId}:${log.group_id}:${log.credential_id}`}
            value={log.credential_name}
            label={t('monitor.logs.drawer.copyCredential')}
            successLabel={t('common.copied')}
            failureLabel={t('common.copyFailed')}
            resolveValue={revealsCredential ? resolveCredentialCopyValue : undefined}
          />
        )}
      </HStack>
    </VStack>
  )
}

function DrawerFinalModel({
  log,
  t,
  finalAttempt,
  upstreamProtocolLabel,
  upstreamReasoningLabel,
}: {
  log: RequestLogDetailDto
  t: T
  finalAttempt: RequestLogAttemptDto | null
  upstreamProtocolLabel: (value: RequestLogDetailDto['upstream_protocol']) => string
  upstreamReasoningLabel: LogDetailLabels['upstreamReasoningLabel']
}) {
  const reasoning = upstreamReasoningLabel(
    finalAttempt?.reasoning ?? null,
    finalAttempt?.route_mode ?? null,
  )
  return (
    <Grid columns={{ minWidth: 180, max: 2 }} gap={3}>
      <VStack gap={0.5}>
        <Text as="span" type="label" color="secondary">
          {t('monitor.logs.drawer.upstreamProtocol')}
        </Text>
        <Text as="span" type="supporting">
          {upstreamProtocolLabel(log.upstream_protocol)}
        </Text>
      </VStack>
      <VStack gap={0.5}>
        <Text as="span" type="label" color="secondary">
          {t('monitor.logs.drawer.upstreamModel')}
        </Text>
        <HStack align="center" gap={1.5} wrap="wrap">
          <Code>{log.upstream_model ?? '—'}</Code>
          {reasoning !== '' && (
            <Text as="span" type="label" color="secondary">
              {reasoning}
            </Text>
          )}
        </HStack>
      </VStack>
    </Grid>
  )
}

function DrawerFinalObservation({ log, t }: { log: RequestLogDetailDto; t: T }) {
  if (log.model_consistency !== 'unknown' && log.model_consistency !== 'mismatch') return null
  const mismatch = log.model_consistency === 'mismatch'
  const tone = mismatch ? 'warning' : 'neutral'
  return (
    <Card variant={mismatch ? 'yellow' : 'muted'} padding={3}>
      <VStack gap={2}>
        <HStack align="center" justify="between" gap={2}>
          <Text as="span" type="label" weight="semibold">
            {t('monitor.logs.drawer.modelObservation')}
          </Text>
          <Badge
            variant={badgeVariants[tone]}
            icon={(() => {
              const ObservationIcon = badgeIcons[tone]
              return <ObservationIcon size={12} aria-hidden="true" />
            })()}
            label={t(
              mismatch
                ? 'monitor.logs.modelConsistency.mismatchLabel'
                : 'monitor.logs.modelConsistency.unknownLabel',
            )}
          />
        </HStack>
        <Grid columns={{ minWidth: 160, max: 2 }} gap={3}>
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.drawer.requestedModel')}
            </Text>
            <Code>{log.upstream_model ?? '—'}</Code>
          </VStack>
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.drawer.reportedModel')}
            </Text>
            <Code>
              {log.upstream_reported_model ?? t('monitor.logs.modelConsistency.notObserved')}
            </Code>
          </VStack>
        </Grid>
      </VStack>
    </Card>
  )
}

export function DrawerFinal(props: DrawerFinalProps) {
  const {
    log,
    open,
    requestId,
    providerUrls,
    t,
    finalGroupName,
    finalChannel,
    groupDeleted,
    groupResolved,
    revealsCredential,
    resolveCredentialCopyValue,
    finalAttempt,
    labels,
  } = props
  const { upstreamProtocolLabel, upstreamReasoningLabel } = labels
  return (
    <VStack as="section" gap={3} paddingBlock={4} data-testid="log-detail__section">
      <Divider />
      <Heading level={3}>{t('monitor.logs.drawer.finalExecution')}</Heading>
      <DrawerFinalRoute
        log={log}
        open={open}
        requestId={requestId}
        providerUrls={providerUrls}
        t={t}
        finalGroupName={finalGroupName}
        finalChannel={finalChannel}
        groupDeleted={groupDeleted}
        groupResolved={groupResolved}
        revealsCredential={revealsCredential}
        resolveCredentialCopyValue={resolveCredentialCopyValue}
      />
      <DrawerFinalModel
        log={log}
        t={t}
        finalAttempt={finalAttempt}
        upstreamProtocolLabel={upstreamProtocolLabel}
        upstreamReasoningLabel={upstreamReasoningLabel}
      />
      <DrawerFinalObservation log={log} t={t} />
    </VStack>
  )
}

export interface DrawerUsageProps {
  log: RequestLogDetailDto
  selfScoped: boolean
  t: T
  locale: string
  cost: LogDetailCost
}

export function DrawerUsage({ log, selfScoped, t, locale, cost }: DrawerUsageProps) {
  const {
    usageDisplayState,
    costDisplayState,
    receipt,
    pricingIdentity,
    cacheRows,
    cacheRateLabel,
    formula,
    usageStateLabel,
    costStateLabel,
    costAmountLabel,
    receiptTotalLabel,
  } = cost
  return (
    <VStack as="section" gap={3} paddingBlock={4} data-testid="log-detail__section">
      <Divider />
      <Collapsible
        data-testid="log-usage-chain"
        defaultIsOpen={false}
        chevronPosition="start"
        trigger={
          <Text as="span" type="supporting" weight="semibold">
            {t('monitor.logs.drawer.usage.title')}
          </Text>
        }
      >
        <VStack gap={3} paddingBlockStart={3}>
          <Grid columns={{ minWidth: 180, max: 2 }} gap={3}>
            <VStack gap={0.5}>
              <Text as="span" type="label" color="secondary">
                {t('monitor.logs.drawer.usage.usageStateLabel')}
              </Text>
              <Text as="span" type="supporting">
                {usageStateLabel}
              </Text>
            </VStack>
            <VStack gap={0.5}>
              <Text as="span" type="label" color="secondary">
                {t('monitor.logs.drawer.usage.costStateLabel')}
              </Text>
              <Text as="span" type="supporting">
                {costStateLabel}
              </Text>
            </VStack>
            {usageDisplayState === 'reported' && (
              <VStack gap={0.5}>
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.tokens.input')}
                </Text>
                <Tooltip content={formatLogTokenCount(log.input_tokens, locale)}>
                  <Text as="span" type="supporting">
                    {formatCompactLogTokenCount(log.input_tokens, locale)}
                  </Text>
                </Tooltip>
              </VStack>
            )}
            {usageDisplayState === 'reported' && (
              <VStack gap={0.5}>
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.tokens.output')}
                </Text>
                <Tooltip content={formatLogTokenCount(log.output_tokens, locale)}>
                  <Text as="span" type="supporting">
                    {formatCompactLogTokenCount(log.output_tokens, locale)}
                  </Text>
                </Tooltip>
              </VStack>
            )}
            {usageDisplayState === 'reported' && log.thinking_tokens !== undefined && (
              <VStack gap={0.5}>
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.tokens.thinking')}
                </Text>
                {log.thinking_tokens === null ? (
                  <Text as="span" type="supporting">
                    —
                  </Text>
                ) : (
                  <Tooltip content={formatLogTokenCount(log.thinking_tokens, locale)}>
                    <Text as="span" type="supporting">
                      {formatCompactLogTokenCount(log.thinking_tokens, locale)}
                    </Text>
                  </Tooltip>
                )}
              </VStack>
            )}
            {cacheRows.map((row) => (
              <VStack gap={0.5} key={row.label}>
                <Text as="span" type="label" color="secondary">
                  {row.label}
                </Text>
                <Text as="span" type="supporting">
                  {formatLogTokenCount(row.value, locale)}
                </Text>
              </VStack>
            ))}
            {cacheRows.length > 0 && (
              <VStack gap={0.5}>
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.tokens.cacheHitRate')}
                </Text>
                <Text as="span" type="supporting">
                  {cacheRateLabel}
                </Text>
              </VStack>
            )}
            {costDisplayState !== 'unpriced' && (
              <VStack gap={0.5}>
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.drawer.usage.estimatedCost')}
                </Text>
                <HStack align="center" gap={1.5}>
                  <Text as="span" type="supporting">
                    {costAmountLabel}
                  </Text>
                  <PricingModeIndicator
                    mode={log.pricing_mode}
                    contextThresholdTokens={log.context_threshold_tokens}
                  />
                </HStack>
              </VStack>
            )}
            {!selfScoped && receipt !== undefined && (
              <VStack gap={0.5}>
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.receipt.identity')}
                </Text>
                <Code>{pricingIdentity}</Code>
              </VStack>
            )}
          </Grid>

          {!selfScoped &&
            costDisplayState !== 'unpriced' &&
            receipt !== undefined &&
            usageDisplayState === 'reported' && (
              <VStack gap={1}>
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.receipt.formula')}
                </Text>
                <Text as="span" type="code">
                  {t('monitor.logs.receipt.input')} = {formula.input}
                </Text>
                <Text as="span" type="code">
                  {t('monitor.logs.receipt.output')} = {formula.output}
                </Text>
                <Text as="span" type="code">
                  {t('monitor.logs.receipt.total')} = {receiptTotalLabel}
                </Text>
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.receipt.rounding')}
                </Text>
              </VStack>
            )}
        </VStack>
      </Collapsible>
    </VStack>
  )
}

export interface DrawerAttemptsProps {
  log: RequestLogDetailDto
  selfScoped: boolean
  t: T
  providerUrls: Record<number, string> | undefined
  groupNames: Record<number, string> | undefined
  groupsLoaded: boolean | undefined
  channelDefinition: (id: string | null | undefined) => ChannelDto | null
  attemptReasonText: (a: RequestLogAttemptDto) => string
  attemptReasonLabel: (a: RequestLogAttemptDto) => string
  attemptErrorCodeNeedsDetails: (a: RequestLogAttemptDto) => boolean
  expandedAttemptErrorMessages: Set<number>
  toggleAttemptErrorMessage: (sequence: number) => void
  labels: LogDetailLabels
  isFinalAttempt: (a: RequestLogAttemptDto) => boolean
  showAttemptOperation: (a: RequestLogAttemptDto) => boolean
}

export function DrawerAttempts(props: DrawerAttemptsProps) {
  const {
    log,
    selfScoped,
    t,
    providerUrls,
    groupNames,
    groupsLoaded,
    channelDefinition,
    attemptReasonText,
    attemptReasonLabel,
    attemptErrorCodeNeedsDetails,
    expandedAttemptErrorMessages,
    toggleAttemptErrorMessage,
    labels,
    isFinalAttempt,
    showAttemptOperation,
  } = props
  const { operationLabel, upstreamProtocolLabel, dispatchStateLabel } = labels
  const groupDeleted = (id: number | null): boolean =>
    id !== null && groupsLoaded === true && groupNames?.[id] === undefined
  const groupResolved = (id: number | null): boolean =>
    id !== null && groupsLoaded === true && groupNames?.[id] !== undefined
  return (
    <AttemptChain
      t={t}
      attempts={log.attempts}
      stream={log.stream}
      selfScoped={selfScoped}
      providerUrls={providerUrls}
      groupDeleted={groupDeleted}
      groupResolved={groupResolved}
      channelDefinition={channelDefinition}
      reasonText={attemptReasonText}
      reasonLabel={attemptReasonLabel}
      errorCodeNeedsDetails={attemptErrorCodeNeedsDetails}
      expandedErrorMessages={expandedAttemptErrorMessages}
      toggleErrorMessage={toggleAttemptErrorMessage}
      operationLabel={operationLabel}
      upstreamProtocolLabel={upstreamProtocolLabel}
      isFinalAttempt={isFinalAttempt}
      showAttemptOperation={showAttemptOperation}
      dispatchStateLabel={dispatchStateLabel}
    />
  )
}
