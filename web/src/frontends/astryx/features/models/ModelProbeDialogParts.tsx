import { Badge, Banner, Button, Collapsible, LayoutFooter, Switch, Icon, Heading, VStack, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { motionStyles } from '../../theme/motion.styles'
import { LoaderCircle } from 'lucide-react'
import type { useIntl } from 'react-intl'

import type { ModelProbeOutcome, ModelProbeResultDto } from '@shared/control/resources/model-probe'
import { formatLocalInstant } from '@shared/lib/format'

import type { useT } from '../../app/i18n'
import { LogIdActions } from './ModelProbeLogIdActions'
import { styles } from './model-probe-dialog-styles'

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
  tone(result: ModelProbeResultDto): 'success' | 'danger' | 'warning'
  outcomeLabel(result: ModelProbeResultDto): string
  reasonLabel(result: ModelProbeResultDto): string
  nextStep(result: ModelProbeResultDto): string
  routeModeLabel(result: ModelProbeResultDto): string
  groupLabel(result: ModelProbeResultDto): string
  isDisabledGroup(result: ModelProbeResultDto): boolean
  groupToggleLabel(groupId: number, groupName: string): string
}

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
        <div {...stylex.props(styles.loading)} role="status">
          <Icon icon={LoaderCircle} size="md" xstyle={motionStyles.spin} />
          <span>{t('monitor.modelProbe.loading')}</span>
        </div>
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
    <Collapsible
      defaultIsOpen={false}
      xstyle={styles.technical}
      trigger={
        <span {...stylex.props(styles.technicalSummary)}>
          {t('monitor.modelProbe.technicalDetails')}
        </span>
      }
    >
      <dl {...stylex.props(styles.details)}>
        <dt {...stylex.props(styles.detailsTerm)}>{t('monitor.modelProbe.fields.group')}</dt>
        <dd {...stylex.props(styles.detailsDesc)}>
          {groupLabel(detail)}
          {isDisabledGroup(detail) && (
            <Badge
              variant="neutral"
              label={t('monitor.modelProbe.disabledBadge')}
              xstyle={styles.disabledBadge}
            />
          )}
        </dd>
        <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
          {t('monitor.modelProbe.fields.model')}
        </dt>
        <dd {...stylex.props(styles.detailsDesc)}>{detail.model}</dd>
        <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
          {t('monitor.modelProbe.fields.outcome')}
        </dt>
        <dd {...stylex.props(styles.detailsDesc)}>{outcomeLabel(detail)}</dd>
        {detail.outcome === 'passed' && (
          <>
            <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
              {t('monitor.modelProbe.fields.recovered')}
            </dt>
            <dd {...stylex.props(styles.detailsDesc)}>
              {detail.recovered
                ? t('monitor.modelProbe.recovered')
                : t('monitor.modelProbe.recoveryNotReported')}
            </dd>
          </>
        )}
        {detail.reason && (
          <>
            <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
              {t('monitor.modelProbe.fields.reason')}
            </dt>
            <dd {...stylex.props(styles.detailsDesc)}>{reasonLabel(detail)}</dd>
          </>
        )}
        {detail.protocol && (
          <>
            <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
              {t('monitor.modelProbe.fields.protocol')}
            </dt>
            <dd {...stylex.props(styles.detailsDesc)}>{detail.protocol}</dd>
          </>
        )}
        <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
          {t('monitor.modelProbe.fields.routeMode')}
        </dt>
        <dd {...stylex.props(styles.detailsDesc)}>{routeModeLabel(detail)}</dd>
        {detail.status_code !== null && (
          <>
            <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
              {t('monitor.modelProbe.fields.statusCode')}
            </dt>
            <dd {...stylex.props(styles.detailsDesc)}>{detail.status_code}</dd>
          </>
        )}
        {detail.latency_ms !== null && (
          <>
            <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
              {t('monitor.modelProbe.fields.latency')}
            </dt>
            <dd {...stylex.props(styles.detailsDesc)}>
              {t('monitor.modelProbe.latency', {
                value: intl.formatNumber(detail.latency_ms),
              })}
            </dd>
          </>
        )}
        {detail.credential_label && (
          <>
            <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
              {t('monitor.modelProbe.fields.credential')}
            </dt>
            <dd {...stylex.props(styles.detailsDesc)}>{detail.credential_label}</dd>
          </>
        )}
        <dt {...stylex.props(styles.detailsTerm, styles.detailsTermSpaced)}>
          {t('monitor.modelProbe.fields.testedAt')}
        </dt>
        <dd {...stylex.props(styles.detailsDesc)}>
          {formatLocalInstant(detail.tested_at_ms, intl.locale)}
        </dd>
      </dl>
    </Collapsible>
  )
}

export function ProbeConclusion({
  labels,
  detail,
  onViewLog,
}: {
  labels: ProbeLabels
  detail: ModelProbeResultDto
  onViewLog(logId: string): void
}) {
  const { t, tone, outcomeLabel, reasonLabel, nextStep, groupLabel, isDisabledGroup } = labels
  return (
    <>
      <section {...stylex.props(styles.conclusion)} aria-live="polite">
        <Heading level={3} xstyle={[styles.conclusionTitle, tone(detail) === 'success' && styles.conclusionSuccess, tone(detail) === 'danger' && styles.conclusionDanger, tone(detail) === 'warning' && styles.conclusionWarning]}>
          {outcomeLabel(detail)}
        </Heading>
        <Text as="p" display="block" xstyle={styles.conclusionMeta}>
          {groupLabel(detail)} · {detail.model}
          {isDisabledGroup(detail) && (
            <Badge
              variant="neutral"
              label={t('monitor.modelProbe.disabledBadge')}
              xstyle={styles.disabledBadge}
            />
          )}
        </Text>
        {detail.reason && <Text as="p" display="block" xstyle={styles.conclusionText}>{reasonLabel(detail)}</Text>}
        <Text as="p" display="block" xstyle={styles.conclusionText}>
          <strong>{t('monitor.modelProbe.nextLabel')}</strong> {nextStep(detail)}
        </Text>
        {isDisabledGroup(detail) && (
          <Text as="p" display="block" xstyle={styles.conclusionMeta}>{t('monitor.modelProbe.disabledResult')}</Text>
        )}
        <Text as="p" display="block" xstyle={styles.conclusionMeta}>{t('monitor.modelProbe.scope')}</Text>
        <div {...stylex.props(styles.meta)}>
          <span>{t('monitor.modelProbe.fields.logId')}:</span>
          {detail.log_id ? (
            <LogIdActions logId={detail.log_id} onViewLog={onViewLog} />
          ) : (
            t('monitor.modelProbe.logUnavailable')
          )}
        </div>
      </section>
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
  onViewLog(logId: string): void
}) {
  const { t, tone, outcomeLabel, reasonLabel, routeModeLabel, groupLabel, isDisabledGroup } = labels
  return (
    <VStack as="ul" xstyle={styles.list}>
      {results.map((result) => {
        const logId = result.log_id
        return (
          <VStack as="li" key={`${result.group_id}:${result.model}`}>
            <div {...stylex.props(styles.row)}>
              <span {...stylex.props(styles.identity)}>
                {groupLabel(result)} · {result.model}
                {isDisabledGroup(result) && (
                  <Badge
                    variant="neutral"
                    label={t('monitor.modelProbe.disabledBadge')}
                    xstyle={styles.disabledBadge}
                  />
                )}
              </span>
              <span
                {...stylex.props(
                  styles.outcome,
                  tone(result) === 'success' && styles.outcomeSuccess,
                  tone(result) === 'danger' && styles.outcomeDanger,
                  tone(result) === 'warning' && styles.outcomeWarning,
                )}
              >
                {outcomeLabel(result)}
              </span>
            </div>
            <div {...stylex.props(styles.meta)}>
              <span>
                {t('monitor.modelProbe.fields.protocol')}:{' '}
                {result.protocol ?? t('monitor.modelProbe.unknownValue')}
              </span>
              <span>
                {t('monitor.modelProbe.fields.routeMode')}: {routeModeLabel(result)}
              </span>
              {result.reason && <span>{reasonLabel(result)}</span>}
              {result.credential_label && (
                <span>
                  {t('monitor.modelProbe.credential', {
                    credential: result.credential_label,
                  })}
                </span>
              )}
              {result.outcome === 'passed' && (
                <span>
                  {result.recovered
                    ? t('monitor.modelProbe.recovered')
                    : t('monitor.modelProbe.recoveryNotReported')}
                </span>
              )}
              {logId && <LogIdActions logId={logId} layout="trailing" onViewLog={onViewLog} />}
            </div>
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
  enablePassedGroups(): void
  disableNotPassedGroups(): void
  resetProposedGroups(): void
  setProposed(groupId: number, value: boolean): void
  apply(): void
}) {
  const { t, groupToggleLabel } = labels
  return (
    <section {...stylex.props(styles.toggle)} aria-labelledby="model-probe-toggle-title">
      <Heading level={3} id="model-probe-toggle-title" xstyle={styles.toggleTitle}>
        {t('monitor.modelProbe.toggle.title')}
      </Heading>
      <Text as="p" display="block" xstyle={styles.toggleHint}>{t('monitor.modelProbe.toggle.hint')}</Text>
      <div {...stylex.props(styles.toggleActions)}>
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
      </div>
      <VStack as="ul" xstyle={styles.toggleList}>
        {groups.map((group) => (
          <VStack as="li" key={group.group_id} xstyle={styles.toggleRow}>
            <span {...stylex.props(styles.toggleIdentity)}>
              {group.group_name === '' ? `#${group.group_id}` : group.group_name}
            </span>
            <span
              {...stylex.props(
                styles.toggleState,
                proposedEnabled.get(group.group_id)
                  ? styles.toggleStateEnabled
                  : styles.toggleStateDisabled,
              )}
            >
              {proposedEnabled.get(group.group_id)
                ? t('monitor.modelProbe.toggle.groupEnabled')
                : t('monitor.modelProbe.toggle.groupDisabled')}
            </span>
            <Switch
              label={groupToggleLabel(group.group_id, group.group_name)}
              isLabelHidden
              size="sm"
              value={proposedEnabled.get(group.group_id) ?? true}
              isDisabled={applying}
              onChange={(checked) => setProposed(group.group_id, checked)}
            />
          </VStack>
        ))}
      </VStack>
      <div {...stylex.props(styles.toggleFooter)}>
        <Button
          variant="primary"
          size="sm"
          isDisabled={applying || !hasChanges}
          label={t('monitor.modelProbe.toggle.apply')}
          onClick={apply}
        />
        {!hasChanges && (
          <span {...stylex.props(styles.toggleNote)}>
            {t('monitor.modelProbe.toggle.noChanges')}
          </span>
        )}
      </div>
    </section>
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
  onStop(): void
  onRetry(): void
  setOpen(open: boolean): void
  setConfirmRetry(value: boolean): void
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
