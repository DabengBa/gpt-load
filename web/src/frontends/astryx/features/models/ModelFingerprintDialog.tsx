import {
  Banner,
  Button,
  Collapsible,
  Dialog,
  VStack,
  Icon,
  Heading,
  Text,
  HStack,
  Stack,
  Tooltip,
} from '@astryxdesign/core'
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
import { styles } from './ModelFingerprintDialog.styles'

type Tone = 'ok' | 'error' | 'warn' | 'neutral'

function pillToneStyle(tone: Tone) {
  switch (tone) {
    case 'ok':
      return styles.pillOk
    case 'error':
      return styles.pillError
    case 'warn':
      return styles.pillWarn
    case 'neutral':
      return styles.pillNeutral
  }
}

function segmentToneStyle(tone: 'ok' | 'error' | 'neutral') {
  switch (tone) {
    case 'ok':
      return styles.segmentOk
    case 'error':
      return styles.segmentError
    case 'neutral':
      return styles.segmentNeutral
  }
}

function dotToneStyle(tone: Tone) {
  switch (tone) {
    case 'ok':
      return styles.dotOk
    case 'error':
      return styles.dotError
    case 'warn':
      return styles.dotWarn
    case 'neutral':
      return styles.dotNeutral
  }
}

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
  format: (value: number | null) => string
  percent: (value: number) => string
  score: (value: number) => string
  setOpen: (next: boolean) => void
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
  tokenWidth: (value: number) => string
  deltaLabel: string
  onRetry: () => void
  onRetryChallenge: (challengeId: string) => void
  onViewLog: (logId: string) => void
}

function createFingerprintView(input: {
  t: FingerprintT
  intl: ReturnType<typeof useIntl>
  id: string
  result: ModelFingerprintResultDto | null
  setOpen: (next: boolean) => void
  onRetry: () => void
  onRetryChallenge: (challengeId: string) => void
  onViewLog: (logId: string) => void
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
    <VStack as="header" xstyle={styles.header}>
      <HStack xstyle={styles.headerLeft}>
        <Heading
          level={2}
          id={id + '-title'}
          xstyle={styles.title}
          tabIndex={-1}
          data-autofocus="dialog-title"
        >
          {title}
        </Heading>
        {result && (
          <Tooltip content={`${result.group_name || `#${result.group_id}`} / ${result.model}`}>
            <Text as="span" type="inherit" xstyle={styles.route}>
              <Text as="span" type="inherit" xstyle={styles.routeGroup}>
                {result.group_name || `#${result.group_id}`}
              </Text>
              <Text as="span" type="inherit" aria-hidden="true">
                /
              </Text>
              <Text as="span" type="inherit" xstyle={styles.routeModel}>
                {result.model}
              </Text>
            </Text>
          </Tooltip>
        )}
      </HStack>
      <HStack xstyle={styles.headerRight}>
        {result && (
          <time
            {...stylex.props(styles.timestamp)}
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
          icon={<Icon icon={X} size="sm" />}
          isDisabled={pending}
          onClick={() => setOpen(false)}
        />
      </HStack>
    </VStack>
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
        <HStack xstyle={styles.loading} role="status">
          <Icon icon={LoaderCircle} size="sm" />
          {t('monitor.modelFingerprint.loading')}
        </HStack>
      )}
      {failure !== null && (
        <>
          <Banner status="error" title={t(`monitor.modelFingerprint.failure.${failure}`)} />
          <Text as="div" type="inherit" display="block">
            <Button
              variant="secondary"
              size="sm"
              label={t('monitor.modelFingerprint.retry')}
              onClick={onRetry}
            />
          </Text>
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
  const decisionTone: Tone = analysis.decision === 'scored' ? 'ok' : 'warn'
  return (
    <HStack xstyle={styles.flags}>
      <Text
        as="span"
        type="inherit"
        xstyle={[styles.pill, pillToneStyle(decisionTone)]}
        data-tone={decisionTone}
      >
        {t(`monitor.modelFingerprint.decision.${analysis.decision}`)}
      </Text>
      {calibrated && analysis.probability !== null ? (
        <Text as="span" type="inherit" xstyle={[styles.pill, styles.pillOk]} data-tone="ok">
          {t('monitor.modelFingerprint.fields.probability')}{' '}
          <Text as="span" type="inherit">
            {percent(analysis.probability)}
          </Text>
        </Text>
      ) : analysis.decision !== 'partial' ? (
        <Text
          as="span"
          type="inherit"
          xstyle={[styles.pill, styles.pillNeutral]}
          data-tone="neutral"
        >
          {t('monitor.modelFingerprint.probabilityUnavailable')}
        </Text>
      ) : null}
    </HStack>
  )
}

function FingerprintVerdictSignals({ view }: { view: FingerprintView }) {
  const { challenges, succeeded, challengeSummary, expected, reported, contextTone, format } = view
  if (!(challenges.length > 0 || (expected !== null && reported !== null))) return null
  return (
    <HStack xstyle={styles.signals}>
      {challenges.length > 0 && (
        <Text as="span" type="inherit" xstyle={styles.segments} aria-label={challengeSummary}>
          {challenges.map((challenge) => {
            const tone = challenge.outcome === 'succeeded' ? 'ok' : 'error'
            return (
              <Stack
                as="span"
                key={challenge.id}
                aria-hidden="true"
                xstyle={[styles.segment, segmentToneStyle(tone)]}
                data-tone={tone}
              />
            )
          })}
          <Text as="span" type="inherit" xstyle={styles.summary}>
            {succeeded}/{challenges.length}
          </Text>
        </Text>
      )}
      {expected !== null && reported !== null && (
        <Text
          as="span"
          type="inherit"
          xstyle={[styles.pill, pillToneStyle(contextTone)]}
          data-tone={contextTone}
          aria-hidden="true"
        >
          {format(expected)} → {format(reported)} tok
        </Text>
      )}
    </HStack>
  )
}

function FingerprintVerdictMain({ view }: { view: FingerprintView }) {
  const { analysis, ranked, prediction, predictionFamily, t, title, score } = view
  return (
    <HStack xstyle={styles.verdictMain}>
      <Stack xstyle={styles.mark}>
        <Icon icon={FingerprintPattern} size="md" />
      </Stack>
      <VStack xstyle={styles.identity}>
        <HStack xstyle={styles.modelLine}>
          <Text as="span" type="inherit" xstyle={styles.model}>
            {prediction ||
              (analysis ? t(`monitor.modelFingerprint.decision.${analysis.decision}`) : title)}
          </Text>
          {predictionFamily && (
            <Text as="span" type="inherit" xstyle={styles.vendor}>
              {predictionFamily}
            </Text>
          )}
          {ranked && analysis !== null && analysis.ranking_score !== null && (
            <Tooltip
              content={t('monitor.modelFingerprint.rankingScore', {
                score: score(analysis.ranking_score),
              })}
            >
              <Text
                as="span"
                type="inherit"
                xstyle={styles.metrics}
                aria-label={t('monitor.modelFingerprint.rankingScore', {
                  score: score(analysis.ranking_score),
                })}
              >
                {score(analysis.ranking_score)}
              </Text>
            </Tooltip>
          )}
        </HStack>
        <FingerprintVerdictFlags view={view} />
      </VStack>
    </HStack>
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
    <HStack xstyle={styles.verdict}>
      <FingerprintVerdictMain view={view} />
      <FingerprintVerdictSignals view={view} />
    </HStack>
  )
}

function FingerprintCandidatesCard({ view }: { view: FingerprintView }) {
  const { candidates, analysis, calibrated, scoreRange, lowestScore, t, score, percent, id } = view
  if (!(candidates.length > 0 && analysis)) return null
  return (
    <section {...stylex.props(styles.card)} aria-labelledby={id + '-candidates'}>
      <HStack xstyle={styles.cardHead}>
        <HStack xstyle={styles.cardLabel}>
          <Heading level={3} xstyle={styles.cardTitle} id={id + '-candidates'}>
            {t('monitor.modelFingerprint.candidatesTitle')}
          </Heading>
          <Collapsible
            defaultIsOpen={false}
            xstyle={styles.notice}
            trigger={
              <Text
                as="span"
                type="inherit"
                xstyle={styles.noticeSummary}
                aria-label={t('monitor.modelFingerprint.rankingInfo')}
              >
                <Text as="span" type="inherit" xstyle={styles.srOnly}>
                  {t('monitor.modelFingerprint.rankingInfo')}
                </Text>
                <Icon icon={Info} size="sm" />
              </Text>
            }
          >
            <Text as="p" display="block" type="inherit" xstyle={styles.noticeText}>
              {t('monitor.modelFingerprint.notice')}
            </Text>
          </Collapsible>
        </HStack>
        <Text as="span" type="inherit" xstyle={styles.meta}>
          {t(
            calibrated
              ? 'monitor.modelFingerprint.probabilityAndScore'
              : 'monitor.modelFingerprint.rankingScoreTitle',
          )}
        </Text>
      </HStack>
      <VStack
        as="ol"
        xstyle={styles.candidateList}
        tabIndex={candidates.length > 5 ? 0 : undefined}
      >
        {candidates.map((candidate, index) => {
          const name = candidate.display_name || candidate.model
          const candidateScore = score(candidate.score)
          const fill = scoreRange > 0 ? (candidate.score - lowestScore) / scoreRange : 0
          const isTop = index === 0
          const hasProbability = calibrated && candidate.probability !== null
          return (
            <VStack as="li" key={candidate.model} xstyle={styles.candidateRow} data-top={isTop}>
              <VStack
                aria-hidden="true"
                xstyle={[
                  styles.candidateFill(`${fill * 100}%`),
                  styles.candidateFillRect,
                  isTop && styles.candidateFillRectTop,
                ]}
              />
              <Text
                as="span"
                type="inherit"
                xstyle={[styles.rank, styles.candidateForeground, isTop && styles.topAccent]}
              >
                #{index + 1}
              </Text>
              <Text
                as="span"
                type="inherit"
                xstyle={[styles.candidateIdentity, styles.candidateForeground]}
              >
                <Text as="span" type="inherit" maxLines={1} xstyle={styles.candidateName}>
                  {name}
                </Text>
                {candidate.family && (
                  <Text as="span" type="inherit" xstyle={styles.candidateVendor}>
                    {candidate.family}
                  </Text>
                )}
              </Text>
              <Text
                as="span"
                type="inherit"
                xstyle={[
                  styles.candidateMetric,
                  styles.candidateForeground,
                  isTop && styles.topAccent,
                ]}
              >
                {hasProbability && candidate.probability !== null && (
                  <Text as="span" type="inherit" xstyle={styles.candidateProbability}>
                    {percent(candidate.probability)}
                  </Text>
                )}
                <Tooltip
                  content={t('monitor.modelFingerprint.rankingScore', { score: candidateScore })}
                >
                  <Text
                    as="span"
                    type="inherit"
                    xstyle={[styles.candidateScore, hasProbability && styles.candidateScoreOffset]}
                    aria-label={t('monitor.modelFingerprint.rankingScore', {
                      score: candidateScore,
                    })}
                  >
                    {candidateScore}
                  </Text>
                </Tooltip>
              </Text>
            </VStack>
          )
        })}
      </VStack>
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
    <section {...stylex.props(styles.card)} aria-labelledby={id + '-context'}>
      <HStack xstyle={styles.cardHead}>
        <HStack xstyle={styles.cardLabel}>
          <Heading level={3} xstyle={styles.cardTitle} id={id + '-context'}>
            {t('monitor.modelFingerprint.contextCheck.title')}
          </Heading>
          <Text
            as="span"
            type="inherit"
            xstyle={[styles.pill, pillToneStyle(contextTone)]}
            data-tone={contextTone}
          >
            {t(`monitor.modelFingerprint.contextCheck.status.${context.status}`)}
          </Text>
        </HStack>
        {contextLog !== null && (
          <Button variant="ghost" size="sm" label={log} onClick={() => onViewLog(contextLog)} />
        )}
      </HStack>
      <VStack xstyle={styles.fidelity}>
        <VStack xstyle={styles.tokenBars}>
          <VStack xstyle={styles.tokenRow}>
            <HStack xstyle={styles.tokenLabel}>
              <Text as="span" type="inherit">
                {t('monitor.modelFingerprint.contextCheck.fields.expectedInputTokens')}
              </Text>
              <strong {...stylex.props(styles.tokenLabelStrong)}>{format(expected)}</strong>
            </HStack>
            <Text as="div" type="inherit" display="block" xstyle={styles.track} aria-hidden="true">
              {expected !== null && (
                <VStack xstyle={[styles.trackBar(tokenWidth(expected)), styles.base]} />
              )}
            </Text>
          </VStack>
          <VStack xstyle={styles.tokenRow}>
            <HStack xstyle={styles.tokenLabel}>
              <Text as="span" type="inherit">
                {t('monitor.modelFingerprint.contextCheck.fields.reportedInputTokens')}
              </Text>
              <strong {...stylex.props(styles.tokenLabelStrong)}>{format(reported)}</strong>
            </HStack>
            <Text
              as="div"
              type="inherit"
              display="block"
              xstyle={styles.track}
              aria-hidden="true"
              data-tone={contextTone}
            >
              {reported !== null && (
                <>
                  <VStack
                    xstyle={[
                      styles.trackBar(tokenWidth(reported)),
                      styles.extra,
                      contextTone === 'warn' && styles.extraWarn,
                    ]}
                  />
                  <VStack
                    xstyle={[
                      styles.trackBar(tokenWidth(Math.min(reported, expected ?? 0))),
                      styles.match,
                    ]}
                  />
                </>
              )}
            </Text>
          </VStack>
        </VStack>
        <HStack xstyle={styles.delta}>
          <Text as="span" type="inherit">
            {t('monitor.modelFingerprint.contextCheck.fields.delta')}
          </Text>
          <strong {...stylex.props(styles.deltaValue)}>{deltaLabel}</strong>
        </HStack>
      </VStack>
    </section>
  )
}

function FingerprintBento({ view }: { view: FingerprintView }) {
  const { candidates, context } = view
  if (!(candidates.length > 0 || context !== null)) return null
  const paired = candidates.length > 0 && context !== null
  return (
    <Stack xstyle={[styles.bento, paired && styles.bentoPaired]} data-paired={String(paired)}>
      <FingerprintCandidatesCard view={view} />
      <FingerprintContextCard view={view} />
    </Stack>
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
    <section {...stylex.props(styles.card)} aria-labelledby={id + '-challenges'}>
      <HStack xstyle={styles.cardHead}>
        <Heading level={3} xstyle={styles.cardTitle} id={id + '-challenges'}>
          {t('monitor.modelFingerprint.challenge.title')}
        </Heading>
        <Text as="span" type="inherit" xstyle={styles.meta}>
          {analysis
            ? t('monitor.modelFingerprint.evidence', {
                used: analysis.used_outputs,
                total: challenges.length,
              })
            : challengeSummary}
        </Text>
      </HStack>
      <VStack as="ul" xstyle={styles.probeList}>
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
            <VStack
              as="li"
              key={challenge.id}
              xstyle={[styles.probeRow, !ok && styles.probeRowError]}
              data-error={!ok}
            >
              <Tooltip content={challenge.id}>
                <HStack xstyle={styles.probeIdentity}>
                  <Stack
                    as="span"
                    xstyle={[styles.dot, dotToneStyle(tone)]}
                    data-tone={tone}
                    aria-hidden="true"
                  />
                  <Text as="span" type="inherit" xstyle={styles.probeTag}>
                    {tag}
                  </Text>
                  {uuid !== undefined && (
                    <Text as="span" type="inherit" xstyle={styles.probeID}>
                      {uuid}
                    </Text>
                  )}
                </HStack>
              </Tooltip>
              <Text
                as="span"
                type="inherit"
                xstyle={[styles.pill, pillToneStyle(tone)]}
                data-tone={tone}
              >
                <Text as="span" type="inherit" xstyle={styles.srOnly}>
                  {t(`monitor.modelFingerprint.challenge.${challenge.outcome}`)}{' '}
                </Text>
                {challenge.status_code ?? unknown}
                {reason !== null && ` ${reason}`}
              </Text>
              <Text as="span" type="inherit" xstyle={styles.latency}>
                {challenge.latency_ms === null
                  ? unknown
                  : t('monitor.modelProbe.latency', { value: format(challenge.latency_ms) })}
              </Text>
              <HStack xstyle={styles.actions}>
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
                  <Text as="span" type="inherit" xstyle={styles.srOnly}>
                    {t('monitor.modelFingerprint.challenge.noLog')}
                  </Text>
                ) : (
                  <Button variant="ghost" size="sm" label={log} onClick={() => onViewLog(logId)} />
                )}
              </HStack>
            </VStack>
          )
        })}
      </VStack>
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
    <VStack xstyle={styles.body}>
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
        <Text as="p" display="block" xstyle={styles.meta}>
          {t('monitor.modelFingerprint.notice')}
        </Text>
      )}
    </VStack>
  )
}

function FingerprintFooter({ view, pending }: { view: FingerprintView; pending: boolean }) {
  const { close, setOpen } = view
  return (
    <footer {...stylex.props(styles.footer)}>
      <Text as="span" type="inherit" xstyle={styles.keyHint} aria-hidden="true">
        <kbd {...stylex.props(styles.keyCap)}>Esc</kbd>
        {close}
      </Text>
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
      xstyle={styles.shell}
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
