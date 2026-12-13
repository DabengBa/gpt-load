import { Banner, Button, Dialog } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { FingerprintPattern, Info, LoaderCircle, X } from 'lucide-react'
import { useId } from 'react'
import { useIntl } from 'react-intl'

import type {
  FingerprintRunFailure,
  ModelFingerprintResultDto,
} from '@shared/control/resources/fingerprint'
import { formatLocalInstant } from '@shared/lib/format'

import { useT } from '../../app/i18n'
import styles from './ModelFingerprintDialog.module.css'

const surfaceStyles = stylex.create({
  shell: {
    flexDirection: 'column',
    minWidth: 0,
    boxSizing: 'border-box',
    margin: 'auto',
    padding: 0,
    overflow: 'hidden',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-sheet)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-text)',
    boxShadow: 'var(--shadow-overlay)',
  },
})

type FingerprintT = ReturnType<typeof useT>
type FingerprintAnalysis = ModelFingerprintResultDto['analysis']
type FingerprintChallenges = NonNullable<ModelFingerprintResultDto['challenges']>
type ContextTone = 'ok' | 'warn' | 'neutral'

interface FingerprintView {
  t: FingerprintT
  intl: ReturnType<typeof useIntl>
  id: string
  title: string
  close: string
  log: string
  unknown: string
  format(value: number | null): string
  percent(value: number): string
  score(value: number): string
  setOpen(next: boolean): void
  analysis: FingerprintAnalysis | null
  ranked: boolean
  calibrated: boolean
  candidates: NonNullable<FingerprintAnalysis>['results']
  prediction: string | null
  predictionFamily: string | null | undefined
  lowestScore: number
  scoreRange: number
  challenges: FingerprintChallenges
  succeeded: number
  challengeSummary: string
  context: ModelFingerprintResultDto['context_check'] | null
  contextLog: string | null
  contextTone: ContextTone
  expected: number | null
  reported: number | null
  tokenWidth(value: number): string
  deltaLabel: string
  onRetry(): void
  onRetryChallenge(challengeId: string): void
  onViewLog(logId: string): void
}

function createFingerprintView(input: {
  t: FingerprintT
  intl: ReturnType<typeof useIntl>
  id: string
  result: ModelFingerprintResultDto | null
  setOpen(next: boolean): void
  onRetry(): void
  onRetryChallenge(challengeId: string): void
  onViewLog(logId: string): void
}): FingerprintView {
  const { t, intl, id, result, setOpen, onRetry, onRetryChallenge, onViewLog } = input
  const title = t('monitor.modelFingerprint.title')
  const close = t('monitor.modelFingerprint.close')
  const log = t('monitor.modelFingerprint.challenge.log')
  const unknown = t('monitor.modelFingerprint.unknownValue')
  const format = (value: number | null) => (value === null ? unknown : intl.formatNumber(value))
  const percent = (value: number) =>
    intl.formatNumber(value, {
      style: 'percent',
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    })
  const score = (value: number) => intl.formatNumber(value, { maximumFractionDigits: 3 })

  const analysis = result?.analysis ?? null
  const ranked = analysis?.decision === 'partial' || analysis?.decision === 'scored'
  const calibrated =
    analysis?.decision === 'scored' &&
    analysis.probability_status === 'reference_calibrated' &&
    analysis.probability_scope === 'reference-closed-set'
  const candidates = ranked ? analysis.results : []
  const prediction = ranked ? analysis.prediction_name || analysis.prediction : null
  const predictionFamily = ranked
    ? analysis.results.find((candidate) => candidate.model === analysis.prediction)?.family
    : null
  const scores = candidates.map((candidate) => candidate.score)
  // Partial rankings can contain negative scores; shift the visual scale without changing the values.
  const lowestScore = Math.min(0, ...scores)
  const scoreRange = Math.max(lowestScore, ...scores) - lowestScore
  const challenges = result?.challenges ?? []
  const succeeded = challenges.filter((challenge) => challenge.outcome === 'succeeded').length
  const challengeSummary = t('monitor.modelFingerprint.challenge.summary', {
    succeeded,
    total: challenges.length,
  })
  const context = result?.context_check ?? null
  const contextLog = context?.log_id ?? null
  const contextTone: ContextTone =
    context?.status === 'no_anomaly'
      ? 'ok'
      : context?.status === 'suspected_injection'
        ? 'warn'
        : 'neutral'
  const expected = context?.expected_input_tokens ?? null
  const reported = context?.reported_input_tokens ?? null
  const tokenScale = Math.max(1, expected ?? 0, reported ?? 0)
  const tokenWidth = (value: number) => `${(value / tokenScale) * 100}%`
  const delta = context?.delta ?? null
  const deltaLabel =
    delta === null ? unknown : intl.formatNumber(delta, { signDisplay: 'exceptZero' })

  return {
    t,
    intl,
    id,
    title,
    close,
    log,
    unknown,
    format,
    percent,
    score,
    setOpen,
    analysis,
    ranked,
    calibrated,
    candidates,
    prediction,
    predictionFamily,
    lowestScore,
    scoreRange,
    challenges,
    succeeded,
    challengeSummary,
    context,
    contextLog,
    contextTone,
    expected,
    reported,
    tokenWidth,
    deltaLabel,
    onRetry,
    onRetryChallenge,
    onViewLog,
  }
}

function FingerprintHeader({
  view,
  result,
  pending,
}: {
  view: FingerprintView
  result: ModelFingerprintResultDto | null
  pending: boolean
}) {
  const { t, intl, id, title, close, setOpen } = view
  return (
    <header className={styles.header}>
      <div className={styles.headerLeft}>
        <h2 id={id + '-title'} className={styles.title} tabIndex={-1} data-autofocus="dialog-title">
          {title}
        </h2>
        {result && (
          <span
            className={styles.route}
            title={`${result.group_name || `#${result.group_id}`} / ${result.model}`}
          >
            <span className={styles.routeGroup}>{result.group_name || `#${result.group_id}`}</span>
            <span aria-hidden="true">/</span>
            <span className={styles.routeModel}>{result.model}</span>
          </span>
        )}
      </div>
      <div className={styles.headerRight}>
        {result && (
          <time
            className={styles.timestamp}
            dateTime={new Date(result.tested_at_ms).toISOString()}
            aria-label={t('monitor.modelFingerprint.fields.detectedAt')}
          >
            {formatLocalInstant(result.tested_at_ms, intl.locale)}
          </time>
        )}
        <Button
          variant="ghost"
          size="sm"
          isIconOnly
          label={close}
          icon={<X size={16} aria-hidden="true" />}
          isDisabled={pending}
          onClick={() => setOpen(false)}
        />
      </div>
    </header>
  )
}

function FingerprintNotices({
  view,
  pending,
  failure,
  retryFailure,
  result,
}: {
  view: FingerprintView
  pending: boolean
  failure: FingerprintRunFailure | null
  retryFailure: FingerprintRunFailure | null
  result: ModelFingerprintResultDto | null
}) {
  const { t, onRetry } = view
  return (
    <>
      {pending && (
        <div className={styles.loading} role="status">
          <LoaderCircle size={16} aria-hidden="true" />
          {t('monitor.modelFingerprint.loading')}
        </div>
      )}
      {failure !== null && (
        <>
          <Banner status="error" title={t(`monitor.modelFingerprint.failure.${failure}`)} />
          <div>
            <Button
              variant="secondary"
              size="sm"
              label={t('monitor.modelFingerprint.retry')}
              onClick={onRetry}
            />
          </div>
        </>
      )}
      {retryFailure !== null && (
        <Banner status="error" title={t(`monitor.modelFingerprint.failure.${retryFailure}`)} />
      )}
      {result?.failure != null && (
        <Banner status="warning" title={t(`monitor.modelFingerprint.failure.${result.failure}`)} />
      )}
    </>
  )
}

function FingerprintVerdictFlags({ view }: { view: FingerprintView }) {
  const { analysis, ranked, calibrated, t, percent } = view
  if (!ranked || !analysis) return null
  return (
    <div className={styles.flags}>
      <span className={styles.pill} data-tone={analysis.decision === 'scored' ? 'ok' : 'warn'}>
        {t(`monitor.modelFingerprint.decision.${analysis.decision}`)}
      </span>
      {calibrated && analysis.probability !== null ? (
        <span className={styles.pill} data-tone="ok">
          {t('monitor.modelFingerprint.fields.probability')}{' '}
          <span>{percent(analysis.probability)}</span>
        </span>
      ) : analysis.decision !== 'partial' ? (
        <span className={styles.pill} data-tone="neutral">
          {t('monitor.modelFingerprint.probabilityUnavailable')}
        </span>
      ) : null}
    </div>
  )
}

function FingerprintVerdictSignals({ view }: { view: FingerprintView }) {
  const { challenges, succeeded, challengeSummary, expected, reported, contextTone, format } = view
  if (!(challenges.length > 0 || (expected !== null && reported !== null))) return null
  return (
    <div className={styles.signals}>
      {challenges.length > 0 && (
        <span className={styles.segments} title={challengeSummary}>
          {challenges.map((challenge) => (
            <span
              key={challenge.id}
              aria-hidden="true"
              className={styles.segment}
              data-tone={challenge.outcome === 'succeeded' ? 'ok' : 'error'}
            />
          ))}
          <span className={styles.summary}>
            {succeeded}/{challenges.length}
          </span>
        </span>
      )}
      {expected !== null && reported !== null && (
        <span className={styles.pill} data-tone={contextTone} aria-hidden="true">
          {format(expected)} → {format(reported)} tok
        </span>
      )}
    </div>
  )
}

function FingerprintVerdictMain({ view }: { view: FingerprintView }) {
  const { analysis, ranked, prediction, predictionFamily, t, title, score } = view
  return (
    <div className={styles.verdictMain}>
      <div className={styles.mark}>
        <FingerprintPattern size={20} aria-hidden="true" />
      </div>
      <div className={styles.identity}>
        <div className={styles.modelLine}>
          <span
            className={styles.model}
            title={prediction ? t('monitor.modelFingerprint.fields.prediction') : undefined}
          >
            {prediction ||
              (analysis ? t(`monitor.modelFingerprint.decision.${analysis.decision}`) : title)}
          </span>
          {predictionFamily && <span className={styles.vendor}>{predictionFamily}</span>}
          {ranked && analysis !== null && analysis.ranking_score !== null && (
            <span
              className={styles.metrics}
              title={t('monitor.modelFingerprint.rankingScore', {
                score: score(analysis.ranking_score),
              })}
            >
              {score(analysis.ranking_score)}
            </span>
          )}
        </div>
        <FingerprintVerdictFlags view={view} />
      </div>
    </div>
  )
}

function FingerprintVerdict({
  view,
  result,
}: {
  view: FingerprintView
  result: ModelFingerprintResultDto | null
}) {
  const { analysis, challenges, context } = view
  if (!(result && (analysis !== null || challenges.length > 0 || context !== null))) return null
  return (
    <div className={styles.verdict}>
      <FingerprintVerdictMain view={view} />
      <FingerprintVerdictSignals view={view} />
    </div>
  )
}

function FingerprintCandidatesCard({ view }: { view: FingerprintView }) {
  const { candidates, analysis, calibrated, scoreRange, lowestScore, t, score, percent, id } = view
  if (!(candidates.length > 0 && analysis)) return null
  return (
    <section className={styles.card} aria-labelledby={id + '-candidates'}>
      <div className={styles.cardHead}>
        <div className={styles.cardLabel}>
          <h3 className={styles.cardTitle} id={id + '-candidates'}>
            {t('monitor.modelFingerprint.candidatesTitle')}
          </h3>
          <details className={styles.notice}>
            <summary aria-label={t('monitor.modelFingerprint.rankingInfo')}>
              <Info size={14} aria-hidden="true" />
            </summary>
            <p>{t('monitor.modelFingerprint.notice')}</p>
          </details>
        </div>
        <span className={styles.meta}>
          {t(
            calibrated
              ? 'monitor.modelFingerprint.probabilityAndScore'
              : 'monitor.modelFingerprint.rankingScoreTitle',
          )}
        </span>
      </div>
      <ol className={styles.candidateList} tabIndex={candidates.length > 5 ? 0 : undefined}>
        {candidates.map((candidate, index) => {
          const name = candidate.display_name || candidate.model
          const candidateScore = score(candidate.score)
          const fill = scoreRange > 0 ? (candidate.score - lowestScore) / scoreRange : 0
          return (
            <li key={candidate.model} className={styles.candidateRow} data-top={index === 0}>
              <svg className={styles.candidateFill} aria-hidden="true">
                <rect width={`${fill * 100}%`} height="100%" rx="7" />
              </svg>
              <span className={styles.rank}>#{index + 1}</span>
              <span className={styles.candidateIdentity}>
                <span className={styles.candidateName} title={name}>
                  {name}
                </span>
                {candidate.family && (
                  <span className={styles.candidateVendor}>{candidate.family}</span>
                )}
              </span>
              <span className={styles.candidateMetric}>
                {calibrated && candidate.probability !== null && (
                  <span className={styles.candidateProbability}>
                    {percent(candidate.probability)}
                  </span>
                )}
                <span
                  className={styles.candidateScore}
                  title={t('monitor.modelFingerprint.rankingScore', {
                    score: candidateScore,
                  })}
                >
                  {candidateScore}
                </span>
              </span>
            </li>
          )
        })}
      </ol>
    </section>
  )
}

function FingerprintContextCard({ view }: { view: FingerprintView }) {
  const {
    context,
    contextLog,
    contextTone,
    expected,
    reported,
    tokenWidth,
    t,
    format,
    id,
    onViewLog,
    log,
    deltaLabel,
  } = view
  if (context === null) return null
  return (
    <section className={styles.card} aria-labelledby={id + '-context'}>
      <div className={styles.cardHead}>
        <div className={styles.cardLabel}>
          <h3 className={styles.cardTitle} id={id + '-context'}>
            {t('monitor.modelFingerprint.contextCheck.title')}
          </h3>
          <span className={styles.pill} data-tone={contextTone}>
            {t(`monitor.modelFingerprint.contextCheck.status.${context.status}`)}
          </span>
        </div>
        {contextLog !== null && (
          <Button variant="ghost" size="sm" label={log} onClick={() => onViewLog(contextLog)} />
        )}
      </div>
      <div className={styles.fidelity}>
        <div className={styles.tokenBars}>
          <div className={styles.tokenRow}>
            <div className={styles.tokenLabel}>
              <span>{t('monitor.modelFingerprint.contextCheck.fields.expectedInputTokens')}</span>
              <strong>{format(expected)}</strong>
            </div>
            <div className={styles.track} aria-hidden="true">
              {expected !== null && (
                <svg>
                  <rect className={styles.base} width={tokenWidth(expected)} height="100%" />
                </svg>
              )}
            </div>
          </div>
          <div className={styles.tokenRow}>
            <div className={styles.tokenLabel}>
              <span>{t('monitor.modelFingerprint.contextCheck.fields.reportedInputTokens')}</span>
              <strong>{format(reported)}</strong>
            </div>
            <div className={styles.track} aria-hidden="true" data-tone={contextTone}>
              {reported !== null && (
                <svg>
                  <rect className={styles.extra} width={tokenWidth(reported)} height="100%" />
                  <rect
                    className={styles.match}
                    width={tokenWidth(Math.min(reported, expected ?? 0))}
                    height="100%"
                  />
                </svg>
              )}
            </div>
          </div>
        </div>
        <div className={styles.delta}>
          <span>{t('monitor.modelFingerprint.contextCheck.fields.delta')}</span>
          <strong className={styles.deltaValue}>{deltaLabel}</strong>
        </div>
      </div>
    </section>
  )
}

function FingerprintBento({ view }: { view: FingerprintView }) {
  const { candidates, context } = view
  if (!(candidates.length > 0 || context !== null)) return null
  return (
    <div className={styles.bento} data-paired={candidates.length > 0 && context !== null}>
      <FingerprintCandidatesCard view={view} />
      <FingerprintContextCard view={view} />
    </div>
  )
}

function FingerprintChallenges({
  view,
  pending,
  result,
}: {
  view: FingerprintView
  pending: boolean
  result: ModelFingerprintResultDto | null
}) {
  const {
    challenges,
    analysis,
    challengeSummary,
    t,
    format,
    unknown,
    log,
    onRetryChallenge,
    onViewLog,
    id,
  } = view
  if (challenges.length === 0) return null
  return (
    <section className={styles.card} aria-labelledby={id + '-challenges'}>
      <div className={styles.cardHead}>
        <h3 className={styles.cardTitle} id={id + '-challenges'}>
          {t('monitor.modelFingerprint.challenge.title')}
        </h3>
        <span className={styles.meta}>
          {analysis
            ? t('monitor.modelFingerprint.evidence', {
                used: analysis.used_outputs,
                total: challenges.length,
              })
            : challengeSummary}
        </span>
      </div>
      <ul className={styles.probeList}>
        {challenges.map((challenge) => {
          const logId = challenge.log_id
          const ok = challenge.outcome === 'succeeded'
          const tone = ok ? 'ok' : 'error'
          const reason =
            challenge.reason === null ? null : t(`monitor.modelProbe.reason.${challenge.reason}`)
          const parsedChallenge = /^(probe-\d+)-(.+)$/.exec(challenge.id)
          const tag = parsedChallenge?.[1] ?? challenge.id
          const uuid = parsedChallenge?.[2]
          return (
            <li key={challenge.id} className={styles.probeRow} data-error={!ok}>
              <div className={styles.probeIdentity} title={challenge.id}>
                <span className={styles.dot} data-tone={tone} aria-hidden="true" />
                <span className={styles.probeTag}>{tag}</span>
                {uuid !== undefined && <span className={styles.probeID}>{uuid}</span>}
              </div>
              <span className={styles.pill} data-tone={tone}>
                <span className={styles.srOnly}>
                  {t(`monitor.modelFingerprint.challenge.${challenge.outcome}`)}{' '}
                </span>
                {challenge.status_code ?? unknown}
                {reason !== null && ` ${reason}`}
              </span>
              <span className={styles.latency}>
                {challenge.latency_ms === null
                  ? unknown
                  : t('monitor.modelProbe.latency', { value: format(challenge.latency_ms) })}
              </span>
              <div className={styles.actions}>
                {result?.run_id != null && challenge.retryable && (
                  <Button
                    variant="ghost"
                    size="sm"
                    label={t('monitor.modelFingerprint.challenge.retry')}
                    isDisabled={pending}
                    onClick={() => onRetryChallenge(challenge.id)}
                  />
                )}
                {logId === null ? (
                  <span className={styles.srOnly}>
                    {t('monitor.modelFingerprint.challenge.noLog')}
                  </span>
                ) : (
                  <Button variant="ghost" size="sm" label={log} onClick={() => onViewLog(logId)} />
                )}
              </div>
            </li>
          )
        })}
      </ul>
    </section>
  )
}

function FingerprintBody({
  view,
  pending,
  failure,
  retryFailure,
  result,
}: {
  view: FingerprintView
  pending: boolean
  failure: FingerprintRunFailure | null
  retryFailure: FingerprintRunFailure | null
  result: ModelFingerprintResultDto | null
}) {
  const { candidates, t } = view
  return (
    <div className={styles.body}>
      <FingerprintNotices
        view={view}
        pending={pending}
        failure={failure}
        retryFailure={retryFailure}
        result={result}
      />
      <FingerprintVerdict view={view} result={result} />
      <FingerprintBento view={view} />
      <FingerprintChallenges view={view} pending={pending} result={result} />
      {result !== null && candidates.length === 0 && (
        <p className={styles.meta}>{t('monitor.modelFingerprint.notice')}</p>
      )}
    </div>
  )
}

function FingerprintFooter({ view, pending }: { view: FingerprintView; pending: boolean }) {
  const { close, setOpen } = view
  return (
    <footer className={styles.footer}>
      <span className={styles.keyHint} aria-hidden="true">
        <kbd>Esc</kbd>
        {close}
      </span>
      <Button
        variant="secondary"
        size="sm"
        isDisabled={pending}
        label={close}
        onClick={() => setOpen(false)}
      />
    </footer>
  )
}

export function ModelFingerprintDialog({
  open,
  pending,
  failure,
  retryFailure,
  result,
  onOpenChange,
  onRetry,
  onRetryChallenge,
  onViewLog,
}: {
  open: boolean
  pending: boolean
  failure: FingerprintRunFailure | null
  retryFailure: FingerprintRunFailure | null
  result: ModelFingerprintResultDto | null
  onOpenChange: (open: boolean) => void
  onRetry: () => void
  onRetryChallenge: (challengeId: string) => void
  onViewLog: (logId: string) => void
}) {
  const t = useT()
  const intl = useIntl()
  const id = useId()
  const setOpen = (next: boolean) => {
    if (next || !pending) onOpenChange(next)
  }
  const view = createFingerprintView({
    t,
    intl,
    id,
    result,
    setOpen,
    onRetry,
    onRetryChallenge,
    onViewLog,
  })

  return (
    <Dialog
      isOpen={open}
      onOpenChange={setOpen}
      aria-labelledby={id + '-title'}
      xstyle={surfaceStyles.shell}
      width="min(840px, calc(100dvw - 16px))"
      maxHeight="calc(100dvh - 16px)"
      padding={0}
    >
      <FingerprintHeader view={view} result={result} pending={pending} />
      <FingerprintBody
        view={view}
        pending={pending}
        failure={failure}
        retryFailure={retryFailure}
        result={result}
      />
      <FingerprintFooter view={view} pending={pending} />
    </Dialog>
  )
}
