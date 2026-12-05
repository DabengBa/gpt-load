import * as stylex from '@stylexjs/stylex'
import {
  AlertDialog,
  Badge,
  Banner,
  Button,
  Dialog,
  DialogHeader,
  Layout,
  LayoutContent,
  LayoutFooter,
  Switch,
} from '@astryxdesign/core'
import { LoaderCircle } from 'lucide-react'
import { useState } from 'react'
import { useIntl } from 'react-intl'

import type { ModelProbeOutcome, ModelProbeResultDto } from '@shared/control/resources/model-probe'
import { formatLocalInstant } from '@shared/lib/format'

import { useT } from '../../app/i18n'

import { styles } from './model-probe-dialog-styles'
import { LogIdActions } from './ModelProbeLogIdActions'

interface ProbeGroup {
  group_id: number
  group_name: string
  outcome: ModelProbeOutcome
}
export interface ModelProbeDialogProps {
  open: boolean
  pending: boolean
  failed: boolean
  stopped: boolean
  results: readonly ModelProbeResultDto[]
  disabledGroupIds: readonly number[]
  completed: number
  total: number
  groupEnabledById?: ReadonlyMap<number, boolean>
  applying: boolean
  hideGroupControls?: boolean
  /** classic update:open */
  onOpenChange(open: boolean): void
  onStop(): void
  onRetry(): void
  onViewLog(logId: string): void
  /** classic apply-enabled */
  onApplyEnabled?(changes: Map<number, boolean>): void
}

/** Classic features/models/ModelProbeDialog.vue — the model-liveness probe dialog. */
export function ModelProbeDialog({
  open,
  pending,
  failed,
  stopped,
  results,
  disabledGroupIds,
  completed,
  total,
  groupEnabledById,
  applying,
  hideGroupControls = false,
  onOpenChange,
  onStop,
  onRetry,
  onViewLog,
  onApplyEnabled,
}: ModelProbeDialogProps) {
  const t = useT()
  const intl = useIntl()

  const detail = total === 1 && results.length === 1 ? results[0] : undefined
  const summary = { passed: 0, failed: 0, inconclusive: 0 }
  for (const result of results) summary[result.outcome] += 1

  const disabledGroupIdSet = new Set(disabledGroupIds)

  const [proposedEnabled, setProposedEnabled] = useState<ReadonlyMap<number, boolean>>(
    () => new Map<number, boolean>(),
  )
  const [initialized, setInitialized] = useState(false)
  const [confirmRetry, setConfirmRetry] = useState(false)

  // Classic watch(props.open): opening re-arms the one-shot seed; closing drops
  // every proposal. Render-time adjustments, not effects.
  const [wasOpen, setWasOpen] = useState(open)
  if (wasOpen !== open) {
    setWasOpen(open)
    if (open) {
      setInitialized(false)
    } else {
      setProposedEnabled(new Map())
      setConfirmRetry(false)
    }
  }

  // Classic watch(props.pending): a fresh run discards proposals so a new
  // round of results never inherits the previous proposal.
  const [wasPending, setWasPending] = useState(pending)
  if (wasPending !== pending) {
    setWasPending(pending)
    if (pending) {
      setInitialized(false)
      setProposedEnabled(new Map())
    }
  }

  // Classic watch([open, pending, results], immediate): once a run settles
  // with results (and no request failure), seed the proposal map from the
  // current group states exactly once per session.
  if (open && !pending && !failed && results.length > 0 && !initialized) {
    const next = new Map<number, boolean>()
    for (const result of results) {
      next.set(result.group_id, groupEnabledById?.get(result.group_id) ?? true)
    }
    setProposedEnabled(next)
    setInitialized(true)
  }

  function currentEnabled(groupId: number): boolean {
    return groupEnabledById?.get(groupId) ?? true
  }

  const groups: ProbeGroup[] = (() => {
    const byId = new Map<
      number,
      { group_id: number; group_name: string; outcomes: ModelProbeOutcome[] }
    >()
    for (const result of results) {
      const entry = byId.get(result.group_id)
      if (entry) {
        entry.outcomes.push(result.outcome)
      } else {
        byId.set(result.group_id, {
          group_id: result.group_id,
          group_name: result.group_name,
          outcomes: [result.outcome],
        })
      }
    }
    return [...byId.values()].map(({ group_id, group_name, outcomes }) => {
      let outcome: ModelProbeOutcome
      if (outcomes.some((o) => o === 'failed')) outcome = 'failed'
      else if (outcomes.every((o) => o === 'passed')) outcome = 'passed'
      else outcome = 'inconclusive'
      return { group_id, group_name, outcome }
    })
  })()

  // Classic computed `diff`: proposals that differ from the current state.
  const changes = new Map<number, boolean>()
  for (const [id, value] of proposedEnabled) {
    if (value !== currentEnabled(id)) changes.set(id, value)
  }
  const hasChanges = changes.size > 0

  function setOpen(next: boolean): void {
    onOpenChange(next)
  }

  function tone(result: ModelProbeResultDto): 'success' | 'danger' | 'warning' {
    if (result.outcome === 'passed') return 'success'
    if (result.outcome === 'failed') return 'danger'
    return 'warning'
  }

  function outcomeLabel(result: ModelProbeResultDto): string {
    return t(`monitor.modelProbe.outcome.${result.outcome}`)
  }

  function reasonLabel(result: ModelProbeResultDto): string {
    return result.reason === null ? '' : t(`monitor.modelProbe.reason.${result.reason}`)
  }

  function nextStep(result: ModelProbeResultDto): string {
    if (result.outcome === 'passed') return t('monitor.modelProbe.next.passed')
    if (result.reason === 'no_schedulable_credential')
      return t('monitor.modelProbe.next.credential')
    if (result.reason === 'target_unavailable') return t('monitor.modelProbe.next.target')
    return t('monitor.modelProbe.next.review')
  }

  function routeModeLabel(result: ModelProbeResultDto): string {
    return result.route_mode === null
      ? t('monitor.modelProbe.unknownValue')
      : t(`monitor.modelProbe.routeMode.${result.route_mode}`)
  }

  function groupLabel(result: ModelProbeResultDto): string {
    return result.group_name === '' ? `#${result.group_id}` : result.group_name
  }

  function isDisabledGroup(result: ModelProbeResultDto): boolean {
    return disabledGroupIdSet.has(result.group_id)
  }

  function groupToggleLabel(groupId: number, groupName: string): string {
    const label = groupName === '' ? `#${groupId}` : groupName
    return `${label}: ${t('monitor.modelProbe.toggle.title')}`
  }

  function setProposed(groupId: number, value: boolean): void {
    const next = new Map(proposedEnabled)
    next.set(groupId, value)
    setProposedEnabled(next)
  }

  function enablePassedGroups(): void {
    const next = new Map(proposedEnabled)
    for (const group of groups) {
      if (group.outcome === 'passed') next.set(group.group_id, true)
    }
    setProposedEnabled(next)
  }

  function disableNotPassedGroups(): void {
    const next = new Map(proposedEnabled)
    for (const group of groups) {
      if (group.outcome !== 'passed') next.set(group.group_id, false)
    }
    setProposedEnabled(next)
  }

  function resetProposedGroups(): void {
    const next = new Map<number, boolean>()
    for (const group of groups) {
      next.set(group.group_id, currentEnabled(group.group_id))
    }
    setProposedEnabled(next)
  }

  function apply(): void {
    if (applying || changes.size === 0) return
    onApplyEnabled?.(new Map(changes))
  }

  return (
    <>
      <Dialog
        isOpen={open}
        onOpenChange={setOpen}
        // Classic model-probe-dialog__surface: 720px ledger-width dialog whose
        // body owns the only scroll region while the footer stays pinned.
        width={720}
        maxHeight="calc(100dvh - 36px)"
      >
        <Layout
          header={
            <DialogHeader
              title={t('monitor.modelProbe.title')}
              subtitle={t('monitor.modelProbe.description')}
              onOpenChange={setOpen}
              hasDivider
            />
          }
          content={
            <LayoutContent isScrollable>
              <div {...stylex.props(styles.body)}>
                {pending && results.length === 0 && (
                  <div {...stylex.props(styles.loading)} role="status">
                    <LoaderCircle
                      size={18}
                      aria-hidden="true"
                      {...stylex.props(styles.loadingSpin)}
                    />
                    <span>{t('monitor.modelProbe.loading')}</span>
                  </div>
                )}
                {failed && <Banner status="error" title={t('monitor.modelProbe.requestFailed')} />}
                {stopped && (
                  <Banner
                    status="warning"
                    title={t(
                      pending ? 'monitor.modelProbe.stopping' : 'monitor.modelProbe.stopped',
                    )}
                  />
                )}
                {total > 1 && (
                  <Banner
                    status="warning"
                    title={t('monitor.modelProbe.progress', { completed, total })}
                  />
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

                {detail !== undefined ? (
                  <>
                    <section {...stylex.props(styles.conclusion)} aria-live="polite">
                      <h3
                        {...stylex.props(
                          styles.conclusionTitle,
                          tone(detail) === 'success' && styles.conclusionSuccess,
                          tone(detail) === 'danger' && styles.conclusionDanger,
                          tone(detail) === 'warning' && styles.conclusionWarning,
                        )}
                      >
                        {outcomeLabel(detail)}
                      </h3>
                      <p {...stylex.props(styles.conclusionMeta)}>
                        {groupLabel(detail)} · {detail.model}
                        {isDisabledGroup(detail) && (
                          <Badge
                            variant="neutral"
                            label={t('monitor.modelProbe.disabledBadge')}
                            xstyle={styles.disabledBadge}
                          />
                        )}
                      </p>
                      {detail.reason && (
                        <p {...stylex.props(styles.conclusionText)}>{reasonLabel(detail)}</p>
                      )}
                      <p {...stylex.props(styles.conclusionText)}>
                        <strong>{t('monitor.modelProbe.nextLabel')}</strong> {nextStep(detail)}
                      </p>
                      {isDisabledGroup(detail) && (
                        <p {...stylex.props(styles.conclusionMeta)}>
                          {t('monitor.modelProbe.disabledResult')}
                        </p>
                      )}
                      <p {...stylex.props(styles.conclusionMeta)}>
                        {t('monitor.modelProbe.scope')}
                      </p>
                      <div {...stylex.props(styles.meta)}>
                        <span>{t('monitor.modelProbe.fields.logId')}:</span>
                        {detail.log_id ? (
                          <LogIdActions logId={detail.log_id} onViewLog={onViewLog} />
                        ) : (
                          t('monitor.modelProbe.logUnavailable')
                        )}
                      </div>
                    </section>
                    <details {...stylex.props(styles.technical)}>
                      <summary {...stylex.props(styles.technicalSummary)}>
                        {t('monitor.modelProbe.technicalDetails')}
                      </summary>
                      <dl {...stylex.props(styles.details)}>
                        <dt {...stylex.props(styles.detailsTerm)}>
                          {t('monitor.modelProbe.fields.group')}
                        </dt>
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
                    </details>
                  </>
                ) : results.length > 0 ? (
                  <ul {...stylex.props(styles.list)}>
                    {results.map((result) => {
                      const logId = result.log_id
                      return (
                        <li key={`${result.group_id}:${result.model}`}>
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
                            {logId && (
                              <LogIdActions logId={logId} layout="trailing" onViewLog={onViewLog} />
                            )}
                          </div>
                        </li>
                      )
                    })}
                  </ul>
                ) : null}

                {!hideGroupControls && total > 1 && !pending && results.length > 0 && !failed && (
                  <section
                    {...stylex.props(styles.toggle)}
                    aria-labelledby="model-probe-toggle-title"
                  >
                    <h3 id="model-probe-toggle-title" {...stylex.props(styles.toggleTitle)}>
                      {t('monitor.modelProbe.toggle.title')}
                    </h3>
                    <p {...stylex.props(styles.toggleHint)}>
                      {t('monitor.modelProbe.toggle.hint')}
                    </p>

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

                    <ul {...stylex.props(styles.toggleList)}>
                      {groups.map((group) => (
                        <li key={group.group_id} {...stylex.props(styles.toggleRow)}>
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
                        </li>
                      ))}
                    </ul>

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
                )}
              </div>
            </LayoutContent>
          }
          footer={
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
          }
        />
      </Dialog>
      <AlertDialog
        isOpen={open && confirmRetry}
        onOpenChange={setConfirmRetry}
        title={t('monitor.modelProbe.disabledConfirm.title')}
        description={t('monitor.modelProbe.disabledConfirm.description')}
        cancelLabel={t('monitor.modelProbe.disabledConfirm.cancel')}
        actionLabel={t('monitor.modelProbe.disabledConfirm.confirm')}
        actionVariant="primary"
        onAction={() => {
          setConfirmRetry(false)
          onRetry()
        }}
      />
    </>
  )
}
