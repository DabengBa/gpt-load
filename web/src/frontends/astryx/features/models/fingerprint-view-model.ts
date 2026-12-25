import type { ModelFingerprintResultDto } from '@shared/control/resources/fingerprint'
import { useIntl } from 'react-intl'

import { useT } from '../../app/i18n'

export type Tone = 'ok' | 'error' | 'warn' | 'neutral'

export const toneToBadgeVariant = {
  ok: 'success',
  error: 'error',
  warn: 'warning',
  neutral: 'neutral',
} as const

export const toneToDotVariant = {
  ok: 'success',
  error: 'error',
  warn: 'warning',
  neutral: 'neutral',
} as const

export type FingerprintT = ReturnType<typeof useT>
type FingerprintAnalysis = ModelFingerprintResultDto['analysis']
type FingerprintChallenges = NonNullable<ModelFingerprintResultDto['challenges']>
type ContextTone = 'ok' | 'warn' | 'neutral'

export interface FingerprintView {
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
  tokenScale: number
  deltaLabel: string
  onRetry: () => void
  onRetryChallenge: (challengeId: string) => void
  onViewLog: (logId: string) => void
}

export function createFingerprintView(input: {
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
    tokenScale,
    deltaLabel,
    onRetry,
    onRetryChallenge,
    onViewLog,
  }
}
