import {
  Badge,
  Banner,
  Button,
  Card,
  Collapsible,
  Divider,
  Grid,
  Heading,
  HStack,
  LayoutFooter,
  Spinner,
  Switch,
  Text,
  VStack,
} from '@astryxdesign/core'
import type { useIntl } from 'react-intl'

import type { ModelProbeOutcome, ModelProbeResultDto } from '@shared/control/resources/model-probe'
import { formatLocalInstant } from '@shared/lib/format'

import type { useT } from '../../app/i18n'
import { LogIdActions } from './ModelProbeLogIdActions'

export interface ProbeGroup {
  group_id: number
  group_name: string
  outcome: ModelProbeOutcome
}

type ProbeT = ReturnType<typeof useT>
type ProbeIntl = ReturnType<typeof useIntl>

export interface ProbeLabels {
  t: ProbeT
  intl: ProbeIntl
  tone: (result: ModelProbeResultDto) => 'success' | 'danger' | 'warning'
  outcomeLabel: (result: ModelProbeResultDto) => string
  reasonLabel: (result: ModelProbeResultDto) => string
  nextStep: (result: ModelProbeResultDto) => string
  routeModeLabel: (result: ModelProbeResultDto) => string
  groupLabel: (result: ModelProbeResultDto) => string
  isDisabledGroup: (result: ModelProbeResultDto) => boolean
  groupToggleLabel: (groupId: number, groupName: string) => string
}

const probeBadgeVariant = {
  success: 'success',
  danger: 'error',
  warning: 'warning',
} as const

export function ProbeBanners({
  labels,
  pending,
  failed,
  stopped,
  results,
  total,
  completed,
  summary,
}: {
  labels: ProbeLabels
  pending: boolean
  failed: boolean
  stopped: boolean
  results: readonly ModelProbeResultDto[]
  total: number
  completed: number
  summary: { passed: number; failed: number; inconclusive: number }
}) {
  const { t } = labels
  return (
    <>
      {pending && results.length === 0 && (
        <Card variant="muted" padding={3}>
          <HStack align="center" gap={2} role="status">
            <Spinner size="md" />
            <Text as="span" type="supporting" color="secondary">
              {t('monitor.modelProbe.loading')}
            </Text>
          </HStack>
        </Card>
      )}
      {failed && <Banner status="error" title={t('monitor.modelProbe.requestFailed')} />}
      {stopped && (
        <Banner
          status="warning"
          title={t(pending ? 'monitor.modelProbe.stopping' : 'monitor.modelProbe.stopped')}
        />
      )}
      {total > 1 && (
        <Banner status="warning" title={t('monitor.modelProbe.progress', { completed, total })} />
      )}
      {total > 1 && results.length > 0 && (
        <Banner
          status="warning"
          title={t('monitor.modelProbe.summary', {
            passed: summary.passed,
            failed: summary.failed,
            inconclusive: summary.inconclusive,
          })}
        />
      )}
    </>
  )
}

function ProbeTechnicalDetails({
  labels,
  detail,
}: {
  labels: ProbeLabels
  detail: ModelProbeResultDto
}) {
  const { t, intl, outcomeLabel, reasonLabel, routeModeLabel, groupLabel, isDisabledGroup } = labels
  return (
    <VStack gap={3}>
      <Divider />
      <Collapsible
        defaultIsOpen={false}
        trigger={
          <Text as="span" type="label" color="accent">
            {t('monitor.modelProbe.technicalDetails')}
          </Text>
        }
      >
        <VStack paddingBlockStart={3}>
          <Grid columns={{ minWidth: 180, max: 2 }} gap={2}>
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.modelProbe.fields.group')}
            </Text>
            <HStack align="center" gap={1.5} wrap="wrap">
              <Text as="span" type="supporting">
                {groupLabel(detail)}
              </Text>
              {isDisabledGroup(detail) && (
                <Badge variant="neutral" label={t('monitor.modelProbe.disabledBadge')} />
              )}
            </HStack>
          </VStack>
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.modelProbe.fields.model')}
            </Text>
            <Text as="span" type="supporting">
              {detail.model}
            </Text>
          </VStack>
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.modelProbe.fields.outcome')}
            </Text>
            <Text as="span" type="supporting">
              {outcomeLabel(detail)}
            </Text>
          </VStack>
          {detail.outcome === 'passed' && (
            <VStack gap={0.5}>
              <Text as="span" type="label" color="secondary">
                {t('monitor.modelProbe.fields.recovered')}
              </Text>
              <Text as="span" type="supporting">
                {detail.recovered
                  ? t('monitor.modelProbe.recovered')
                  : t('monitor.modelProbe.recoveryNotReported')}
              </Text>
            </VStack>
          )}
          {detail.reason && (
            <VStack gap={0.5}>
              <Text as="span" type="label" color="secondary">
                {t('monitor.modelProbe.fields.reason')}
              </Text>
              <Text as="span" type="supporting">
                {reasonLabel(detail)}
              </Text>
            </VStack>
          )}
          {detail.protocol && (
            <VStack gap={0.5}>
              <Text as="span" type="label" color="secondary">
                {t('monitor.modelProbe.fields.protocol')}
              </Text>
              <Text as="span" type="supporting">
                {detail.protocol}
              </Text>
            </VStack>
          )}
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.modelProbe.fields.routeMode')}
            </Text>
            <Text as="span" type="supporting">
              {routeModeLabel(detail)}
            </Text>
          </VStack>
          {detail.status_code !== null && (
            <VStack gap={0.5}>
              <Text as="span" type="label" color="secondary">
                {t('monitor.modelProbe.fields.statusCode')}
              </Text>
              <Text as="span" type="supporting">
                {detail.status_code}
              </Text>
            </VStack>
          )}
          {detail.latency_ms !== null && (
            <VStack gap={0.5}>
              <Text as="span" type="label" color="secondary">
                {t('monitor.modelProbe.fields.latency')}
              </Text>
              <Text as="span" type="supporting">
                {t('monitor.modelProbe.latency', {
                  value: intl.formatNumber(detail.latency_ms),
                })}
              </Text>
            </VStack>
          )}
          {detail.credential_label && (
            <VStack gap={0.5}>
              <Text as="span" type="label" color="secondary">
                {t('monitor.modelProbe.fields.credential')}
              </Text>
              <Text as="span" type="supporting">
                {detail.credential_label}
              </Text>
            </VStack>
          )}
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.modelProbe.fields.testedAt')}
            </Text>
            <Text as="span" type="supporting">
              {formatLocalInstant(detail.tested_at_ms, intl.locale)}
            </Text>
          </VStack>
          </Grid>
        </VStack>
      </Collapsible>
    </VStack>
  )
}

export function ProbeConclusion({
  labels,
  detail,
  onViewLog,
}: {
  labels: ProbeLabels
  detail: ModelProbeResultDto
  onViewLog: (logId: string) => void
}) {
  const { t, tone, outcomeLabel, reasonLabel, nextStep, groupLabel, isDisabledGroup } = labels
  return (
    <>
      <VStack as="section" gap={2} aria-live="polite">
        <HStack align="center" gap={2} wrap="wrap">
          <Heading level={3}>{outcomeLabel(detail)}</Heading>
          <Badge variant={probeBadgeVariant[tone(detail)]} label={outcomeLabel(detail)} />
        </HStack>
        <HStack align="center" gap={1.5} wrap="wrap">
          <Text as="span" type="supporting" color="secondary">
            {groupLabel(detail)} · {detail.model}
          </Text>
          {isDisabledGroup(detail) && (
            <Badge variant="neutral" label={t('monitor.modelProbe.disabledBadge')} />
          )}
        </HStack>
        {detail.reason && (
          <Text as="p" display="block">
            {reasonLabel(detail)}
          </Text>
        )}
        <Text as="p" display="block">
          <Text as="span" weight="semibold">
            {t('monitor.modelProbe.nextLabel')}
          </Text>{' '}
          {nextStep(detail)}
        </Text>
        {isDisabledGroup(detail) && (
          <Text as="p" display="block" type="supporting" color="secondary">
            {t('monitor.modelProbe.disabledResult')}
          </Text>
        )}
        <Text as="p" display="block" type="supporting" color="secondary">
          {t('monitor.modelProbe.scope')}
        </Text>
        <HStack align="center" wrap="wrap" gap={2}>
          <Text as="span" type="supporting" color="secondary">
            {t('monitor.modelProbe.fields.logId')}:
          </Text>
          {detail.log_id ? (
            <LogIdActions logId={detail.log_id} onViewLog={onViewLog} />
          ) : (
            <Text as="span" type="supporting" color="secondary">
              {t('monitor.modelProbe.logUnavailable')}
            </Text>
          )}
        </HStack>
      </VStack>
      <ProbeTechnicalDetails labels={labels} detail={detail} />
    </>
  )
}

export function ProbeResultRows({
  labels,
  results,
  onViewLog,
}: {
  labels: ProbeLabels
  results: readonly ModelProbeResultDto[]
  onViewLog: (logId: string) => void
}) {
  const { t, tone, outcomeLabel, reasonLabel, routeModeLabel, groupLabel, isDisabledGroup } = labels
  return (
    <VStack as="ul" gap={3} padding={0}>
      {results.map((result) => {
        const logId = result.log_id
        return (
          <VStack as="li" key={`${result.group_id}:${result.model}`} gap={1}>
            <HStack align="center" justify="between" gap={2} wrap="wrap">
              <HStack align="center" gap={1.5} wrap="wrap">
                <Text as="span" weight="semibold">
                  {groupLabel(result)} · {result.model}
                </Text>
                {isDisabledGroup(result) && (
                  <Badge variant="neutral" label={t('monitor.modelProbe.disabledBadge')} />
                )}
              </HStack>
              <Badge variant={probeBadgeVariant[tone(result)]} label={outcomeLabel(result)} />
            </HStack>
            <HStack align="center" wrap="wrap" gap={2}>
              <Text as="span" type="supporting" color="secondary">
                {t('monitor.modelProbe.fields.protocol')}:{' '}
                {result.protocol ?? t('monitor.modelProbe.unknownValue')}
              </Text>
              <Text as="span" type="supporting" color="secondary">
                {t('monitor.modelProbe.fields.routeMode')}: {routeModeLabel(result)}
              </Text>
              {result.reason && (
                <Text as="span" type="supporting" color="secondary">
                  {reasonLabel(result)}
                </Text>
              )}
              {result.credential_label && (
                <Text as="span" type="supporting" color="secondary">
                  {t('monitor.modelProbe.credential', {
                    credential: result.credential_label,
                  })}
                </Text>
              )}
              {result.outcome === 'passed' && (
                <Text as="span" type="supporting" color="secondary">
                  {result.recovered
                    ? t('monitor.modelProbe.recovered')
                    : t('monitor.modelProbe.recoveryNotReported')}
                </Text>
              )}
              {logId && <LogIdActions logId={logId} layout="trailing" onViewLog={onViewLog} />}
            </HStack>
          </VStack>
        )
      })}
    </VStack>
  )
}

export function ProbeToggleSection({
  labels,
  groups,
  proposedEnabled,
  applying,
  hasChanges,
  enablePassedGroups,
  disableNotPassedGroups,
  resetProposedGroups,
  setProposed,
  apply,
}: {
  labels: ProbeLabels
  groups: readonly ProbeGroup[]
  proposedEnabled: ReadonlyMap<number, boolean>
  applying: boolean
  hasChanges: boolean
  enablePassedGroups: () => void
  disableNotPassedGroups: () => void
  resetProposedGroups: () => void
  setProposed: (groupId: number, value: boolean) => void
  apply: () => void
}) {
  const { t, groupToggleLabel } = labels
  return (
    <VStack as="section" gap={3} aria-labelledby="model-probe-toggle-title">
      <Divider />
      <Heading level={3} id="model-probe-toggle-title">
        {t('monitor.modelProbe.toggle.title')}
      </Heading>
      <Text as="p" display="block" type="supporting" color="secondary">
        {t('monitor.modelProbe.toggle.hint')}
      </Text>
      <HStack wrap="wrap" gap={2}>
        <Button
          variant="secondary"
          size="sm"
          label={t('monitor.modelProbe.toggle.enablePassed')}
          onClick={enablePassedGroups}
        />
        <Button
          variant="secondary"
          size="sm"
          label={t('monitor.modelProbe.toggle.disableNotPassed')}
          onClick={disableNotPassedGroups}
        />
        <Button
          variant="secondary"
          size="sm"
          label={t('monitor.modelProbe.toggle.reset')}
          onClick={resetProposedGroups}
        />
      </HStack>
      <VStack as="ul" gap={2} padding={0}>
        {groups.map((group) => {
          const enabled = proposedEnabled.get(group.group_id) ?? true
          return (
            <HStack
              as="li"
              key={group.group_id}
              align="center"
              justify="between"
              gap={2}
              wrap="wrap"
            >
              <Text as="span" weight="semibold">
                {group.group_name === '' ? `#${group.group_id}` : group.group_name}
              </Text>
              <HStack align="center" gap={2}>
                <Badge
                  variant={enabled ? 'success' : 'neutral'}
                  label={
                    enabled
                      ? t('monitor.modelProbe.toggle.groupEnabled')
                      : t('monitor.modelProbe.toggle.groupDisabled')
                  }
                />
                <Switch
                  label={groupToggleLabel(group.group_id, group.group_name)}
                  isLabelHidden
                  size="sm"
                  value={enabled}
                  isDisabled={applying}
                  onChange={(checked) => setProposed(group.group_id, checked)}
                />
              </HStack>
            </HStack>
          )
        })}
      </VStack>
      <HStack align="center" gap={2}>
        <Button
          variant="primary"
          size="sm"
          isDisabled={applying || !hasChanges}
          label={t('monitor.modelProbe.toggle.apply')}
          onClick={apply}
        />
        {!hasChanges && (
          <Text as="span" type="supporting" color="secondary">
            {t('monitor.modelProbe.toggle.noChanges')}
          </Text>
        )}
      </HStack>
    </VStack>
  )
}

export function ProbeFooter({
  t,
  pending,
  total,
  stopped,
  disabledGroupIds,
  onStop,
  onRetry,
  setOpen,
  setConfirmRetry,
}: {
  t: ProbeT
  pending: boolean
  total: number
  stopped: boolean
  disabledGroupIds: readonly number[]
  onStop: () => void
  onRetry: () => void
  setOpen: (open: boolean) => void
  setConfirmRetry: (value: boolean) => void
}) {
  return (
    <LayoutFooter hasDivider>
      {pending && (
        <Button
          variant="secondary"
          size="sm"
          label={t('monitor.modelProbe.stop')}
          onClick={onStop}
          isDisabled={stopped}
        />
      )}
      {!pending && total === 1 && (
        <Button
          variant="primary"
          size="sm"
          label={t('monitor.modelProbe.retry')}
          onClick={() => {
            if (disabledGroupIds.length > 0) setConfirmRetry(true)
            else onRetry()
          }}
        />
      )}
      <Button
        variant="secondary"
        size="sm"
        label={t('monitor.modelProbe.close')}
        onClick={() => setOpen(false)}
      />
    </LayoutFooter>
  )
}
