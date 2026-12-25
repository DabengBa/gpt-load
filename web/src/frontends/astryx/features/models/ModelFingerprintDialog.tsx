import {
  Badge,
  Banner,
  Button,
  Card,
  Code,
  Collapsible,
  Dialog,
  Divider,
  Grid,
  Heading,
  HStack,
  Icon,
  Kbd,
  Layout,
  LayoutContent,
  LayoutFooter,
  ProgressBar,
  ScrollableArea,
  Spinner,
  StatusDot,
  Text,
  Tooltip,
  VisuallyHidden,
  VStack,
} from '@astryxdesign/core'
import { FingerprintPattern, Info, X } from 'lucide-react'
import { useId } from 'react'
import { useIntl } from 'react-intl'

import type {
  FingerprintRunFailure,
  ModelFingerprintResultDto,
} from '@shared/control/resources/fingerprint'
import { formatLocalInstant } from '@shared/lib/format'

import { useT } from '../../app/i18n'

type Tone = 'ok' | 'error' | 'warn' | 'neutral'

const toneToBadgeVariant = {
  ok: 'success',
  error: 'error',
  warn: 'warning',
  neutral: 'neutral',
} as const

const toneToDotVariant = {
  ok: 'success',
  error: 'error',
  warn: 'warning',
  neutral: 'neutral',
} as const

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
  tokenScale: number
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
    <VStack as="header">
      <HStack align="center" justify="between" wrap="wrap" gap={3} paddingBlock={3} paddingInline={5}>
        <HStack align="center" wrap="wrap" gap={3}>
          <Heading
            level={2}
            id={id + '-title'}
            tabIndex={-1}
            data-autofocus="dialog-title"
          >
            {title}
          </Heading>
          {result && (
            <Tooltip content={`${result.group_name || `#${result.group_id}`} / ${result.model}`}>
              <HStack align="center" gap={1.5}>
                <Text as="span" type="supporting" color="secondary" maxLines={1}>
                  {result.group_name || `#${result.group_id}`}
                </Text>
                <Text as="span" type="supporting" color="secondary" aria-hidden="true">
                  /
                </Text>
                <Code>{result.model}</Code>
              </HStack>
            </Tooltip>
          )}
        </HStack>
        <HStack align="center" gap={2}>
          {result && (
            <Text as="span" type="supporting" color="secondary">
              <time
                dateTime={new Date(result.tested_at_ms).toISOString()}
                aria-label={t('monitor.modelFingerprint.fields.detectedAt')}
              >
                {formatLocalInstant(result.tested_at_ms, intl.locale)}
              </time>
            </Text>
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
      </HStack>
      <Divider />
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
        <HStack align="center" gap={2} role="status">
          <Spinner size="sm" />
          <Text as="span" type="supporting" color="secondary">
            {t('monitor.modelFingerprint.loading')}
          </Text>
        </HStack>
      )}
      {failure !== null && (
        <VStack gap={2}>
          <Banner status="error" title={t(`monitor.modelFingerprint.failure.${failure}`)} />
          <HStack>
            <Button
              variant="secondary"
              size="sm"
              label={t('monitor.modelFingerprint.retry')}
              onClick={onRetry}
            />
          </HStack>
        </VStack>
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
    <HStack align="center" wrap="wrap" gap={1.5}>
      <Badge
        variant={toneToBadgeVariant[decisionTone]}
        label={t(`monitor.modelFingerprint.decision.${analysis.decision}`)}
        data-tone={decisionTone}
      />
      {calibrated && analysis.probability !== null ? (
        <HStack align="center" gap={1} data-tone="ok">
          <Badge
            variant="success"
            label={`${t('monitor.modelFingerprint.fields.probability')} ${percent(analysis.probability)}`}
          />
        </HStack>
      ) : analysis.decision !== 'partial' ? (
        <Badge
          variant="neutral"
          label={t('monitor.modelFingerprint.probabilityUnavailable')}
          data-tone="neutral"
        />
      ) : null}
    </HStack>
  )
}

function FingerprintVerdictSignals({ view }: { view: FingerprintView }) {
  const { challenges, succeeded, challengeSummary, expected, reported, contextTone, format } = view
  if (!(challenges.length > 0 || (expected !== null && reported !== null))) return null
  return (
    <HStack align="center" wrap="wrap" gap={3}>
      {challenges.length > 0 && (
        <HStack align="center" gap={1.5} aria-label={challengeSummary}>
          {challenges.map((challenge) => {
            const tone = challenge.outcome === 'succeeded' ? 'ok' : 'error'
            return (
              <StatusDot
                key={challenge.id}
                variant={toneToDotVariant[tone]}
                label={challenge.outcome}
                data-tone={tone}
              />
            )
          })}
          <Text as="span" type="supporting" weight="semibold">
            {succeeded}/{challenges.length}
          </Text>
        </HStack>
      )}
      {expected !== null && reported !== null && (
        <Badge
          variant={toneToBadgeVariant[contextTone]}
          label={`${format(expected)} → ${format(reported)} tok`}
          data-tone={contextTone}
          aria-hidden="true"
        />
      )}
    </HStack>
  )
}

function FingerprintVerdictMain({ view }: { view: FingerprintView }) {
  const { analysis, ranked, prediction, predictionFamily, t, title, score } = view
  return (
    <HStack align="center" gap={3}>
      <Card variant="blue" padding={2}>
        <Icon icon={FingerprintPattern} size="md" />
      </Card>
      <VStack gap={1.5}>
        <HStack align="center" wrap="wrap" gap={2}>
          <Text as="span" type="large" weight="semibold">
            {prediction ||
              (analysis ? t(`monitor.modelFingerprint.decision.${analysis.decision}`) : title)}
          </Text>
          {predictionFamily && (
            <Badge variant="neutral" label={predictionFamily} />
          )}
          {ranked && analysis !== null && analysis.ranking_score !== null && (
            <Tooltip
              content={t('monitor.modelFingerprint.rankingScore', {
                score: score(analysis.ranking_score),
              })}
            >
              <Text
                as="span"
                type="code"
                color="accent"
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
    <Card variant="muted" padding={4}>
      <HStack align="center" justify="between" wrap="wrap" gap={4}>
        <FingerprintVerdictMain view={view} />
        <FingerprintVerdictSignals view={view} />
      </HStack>
    </Card>
  )
}

function FingerprintCandidatesCard({ view }: { view: FingerprintView }) {
  const { candidates, analysis, calibrated, scoreRange, lowestScore, t, score, percent, id } = view
  if (!(candidates.length > 0 && analysis)) return null
  return (
    <Card padding={0} aria-labelledby={id + '-candidates'}>
      <VStack gap={0}>
        <HStack align="center" justify="between" wrap="wrap" gap={2} paddingBlock={2} paddingInline={3}>
          <HStack align="center" wrap="wrap" gap={2}>
            <Heading level={3} id={id + '-candidates'}>
              {t('monitor.modelFingerprint.candidatesTitle')}
            </Heading>
            <Collapsible
              defaultIsOpen={false}
              trigger={
                <HStack as="span" align="center" gap={1} aria-label={t('monitor.modelFingerprint.rankingInfo')}>
                  <VisuallyHidden>{t('monitor.modelFingerprint.rankingInfo')}</VisuallyHidden>
                  <Icon icon={Info} size="sm" />
                </HStack>
              }
            >
              <VStack paddingBlockStart={2}>
                <Text as="p" display="block" type="supporting" color="secondary">
                  {t('monitor.modelFingerprint.notice')}
                </Text>
              </VStack>
            </Collapsible>
          </HStack>
          <Text as="span" type="supporting" color="secondary">
            {t(
              calibrated
                ? 'monitor.modelFingerprint.probabilityAndScore'
                : 'monitor.modelFingerprint.rankingScoreTitle',
            )}
          </Text>
        </HStack>
        <Divider />
        <ScrollableArea
          label={t('monitor.modelFingerprint.candidatesTitle')}
          height={candidates.length > 5 ? 188 : undefined}
          padding={3}
        >
          <VStack as="ol" gap={2} data-fingerprint-candidates="">
            {candidates.map((candidate, index) => {
              const name = candidate.display_name || candidate.model
              const candidateScore = score(candidate.score)
              const fill = scoreRange > 0 ? ((candidate.score - lowestScore) / scoreRange) * 100 : 0
              const isTop = index === 0
              const hasProbability = calibrated && candidate.probability !== null
              return (
                <VStack as="li" key={candidate.model} gap={1} data-top={isTop}>
                  <HStack align="center" justify="between" gap={2}>
                    <HStack align="center" gap={2}>
                      <Text
                        as="span"
                        type="code"
                        color={isTop ? 'accent' : 'secondary'}
                      >
                        #{index + 1}
                      </Text>
                      <Text as="span" type="code" weight={isTop ? 'semibold' : undefined} maxLines={1}>
                        {name}
                      </Text>
                      {candidate.family && (
                        <Text as="span" type="label" color="secondary">
                          {candidate.family}
                        </Text>
                      )}
                    </HStack>
                    <HStack align="center" gap={2}>
                      {hasProbability && candidate.probability !== null && (
                        <Text as="span" type="code" color="accent" weight="semibold">
                          {percent(candidate.probability)}
                        </Text>
                      )}
                      <Tooltip
                        content={t('monitor.modelFingerprint.rankingScore', { score: candidateScore })}
                      >
                        <Text
                          as="span"
                          type="code"
                          color={isTop ? 'accent' : 'secondary'}
                          aria-label={t('monitor.modelFingerprint.rankingScore', {
                            score: candidateScore,
                          })}
                        >
                          {candidateScore}
                        </Text>
                      </Tooltip>
                    </HStack>
                  </HStack>
                  <ProgressBar
                    value={fill}
                    max={100}
                    label={t('monitor.modelFingerprint.rankingScore', { score: candidateScore })}
                    isLabelHidden
                    variant={isTop ? 'accent' : 'neutral'}
                  />
                </VStack>
              )
            })}
          </VStack>
        </ScrollableArea>
      </VStack>
    </Card>
  )
}

function FingerprintContextCard({ view }: { view: FingerprintView }) {
  const {
    context,
    contextLog,
    contextTone,
    expected,
    reported,
    tokenScale,
    t,
    format,
    id,
    onViewLog,
    log,
    deltaLabel,
  } = view
  if (context === null) return null
  return (
    <Card padding={0} aria-labelledby={id + '-context'}>
      <VStack gap={0}>
        <HStack align="center" justify="between" wrap="wrap" gap={2} paddingBlock={2} paddingInline={3}>
          <HStack align="center" wrap="wrap" gap={2}>
            <Heading level={3} id={id + '-context'}>
              {t('monitor.modelFingerprint.contextCheck.title')}
            </Heading>
            <Badge
              variant={toneToBadgeVariant[contextTone]}
              label={t(`monitor.modelFingerprint.contextCheck.status.${context.status}`)}
              data-tone={contextTone}
            />
          </HStack>
          {contextLog !== null && (
            <Button variant="ghost" size="sm" label={log} onClick={() => onViewLog(contextLog)} />
          )}
        </HStack>
        <Divider />
        <VStack gap={3} padding={3}>
          <VStack gap={1.5}>
            <HStack align="center" justify="between" gap={2}>
              <Text as="span" type="supporting" color="secondary">
                {t('monitor.modelFingerprint.contextCheck.fields.expectedInputTokens')}
              </Text>
              <Text as="span" type="code" weight="semibold">
                {format(expected)}
              </Text>
            </HStack>
            <ProgressBar
              value={expected ?? 0}
              max={tokenScale}
              label={t('monitor.modelFingerprint.contextCheck.fields.expectedInputTokens')}
              isLabelHidden
              variant="neutral"
            />
          </VStack>
          <VStack gap={1.5} data-tone={contextTone}>
            <HStack align="center" justify="between" gap={2}>
              <Text as="span" type="supporting" color="secondary">
                {t('monitor.modelFingerprint.contextCheck.fields.reportedInputTokens')}
              </Text>
              <Text as="span" type="code" weight="semibold">
                {format(reported)}
              </Text>
            </HStack>
            <ProgressBar
              value={reported ?? 0}
              max={tokenScale}
              label={t('monitor.modelFingerprint.contextCheck.fields.reportedInputTokens')}
              isLabelHidden
              variant={contextTone === 'warn' ? 'warning' : 'success'}
            />
          </VStack>
          <Card variant="muted" padding={3}>
            <HStack align="center" justify="between" gap={2}>
              <Text as="span" type="supporting" color="secondary">
                {t('monitor.modelFingerprint.contextCheck.fields.delta')}
              </Text>
              <Text as="span" type="large" weight="semibold">
                {deltaLabel}
              </Text>
            </HStack>
          </Card>
        </VStack>
      </VStack>
    </Card>
  )
}

function FingerprintBento({ view }: { view: FingerprintView }) {
  const { candidates, context } = view
  if (!(candidates.length > 0 || context !== null)) return null
  const paired = candidates.length > 0 && context !== null
  return (
    <Grid columns={paired ? { minWidth: 300, max: 2 } : 1} gap={3} data-paired={String(paired)}>
      <FingerprintCandidatesCard view={view} />
      <FingerprintContextCard view={view} />
    </Grid>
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
    <Card padding={0} aria-labelledby={id + '-challenges'}>
      <VStack gap={0}>
        <HStack align="center" justify="between" wrap="wrap" gap={2} paddingBlock={2} paddingInline={3}>
          <Heading level={3} id={id + '-challenges'}>
            {t('monitor.modelFingerprint.challenge.title')}
          </Heading>
          <Text as="span" type="supporting" color="secondary">
            {analysis
              ? t('monitor.modelFingerprint.evidence', {
                  used: analysis.used_outputs,
                  total: challenges.length,
                })
              : challengeSummary}
          </Text>
        </HStack>
        <Divider />
        <VStack as="ul" gap={0} padding={0}>
          {challenges.map((challenge, index) => {
            const logId = challenge.log_id
            const ok = challenge.outcome === 'succeeded'
            const tone = ok ? 'ok' : 'error'
            const reason =
              challenge.reason === null ? null : t(`monitor.modelProbe.reason.${challenge.reason}`)
            const parsedChallenge = /^(probe-\d+)-(.+)$/.exec(challenge.id)
            const tag = parsedChallenge?.[1] ?? challenge.id
            const uuid = parsedChallenge?.[2]
            const statusText = `${challenge.status_code ?? unknown}${reason !== null ? ` ${reason}` : ''}`
            return (
              <VStack as="li" key={challenge.id} gap={0} data-error={!ok}>
                {index > 0 && <Divider />}
                <HStack align="center" justify="between" wrap="wrap" gap={3} paddingBlock={2} paddingInline={3}>
                  <Tooltip content={challenge.id}>
                    <HStack align="center" gap={2}>
                      <StatusDot
                        variant={toneToDotVariant[tone]}
                        label={t(`monitor.modelFingerprint.challenge.${challenge.outcome}`)}
                        data-tone={tone}
                      />
                      <Code>{tag}</Code>
                      {uuid !== undefined && (
                        <Text as="span" type="code" color="secondary">
                          {uuid}
                        </Text>
                      )}
                    </HStack>
                  </Tooltip>
                  <HStack align="center" wrap="wrap" gap={2}>
                    <VisuallyHidden>
                      {t(`monitor.modelFingerprint.challenge.${challenge.outcome}`)}
                    </VisuallyHidden>
                    <Badge
                      variant={toneToBadgeVariant[tone]}
                      label={statusText}
                      data-tone={tone}
                    />
                    <Text as="span" type="code" color="secondary">
                      {challenge.latency_ms === null
                        ? unknown
                        : t('monitor.modelProbe.latency', { value: format(challenge.latency_ms) })}
                    </Text>
                    <HStack align="center" gap={1}>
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
                        <VisuallyHidden>{t('monitor.modelFingerprint.challenge.noLog')}</VisuallyHidden>
                      ) : (
                        <Button variant="ghost" size="sm" label={log} onClick={() => onViewLog(logId)} />
                      )}
                    </HStack>
                  </HStack>
                </HStack>
              </VStack>
            )
          })}
        </VStack>
      </VStack>
    </Card>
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
    <VStack gap={3}>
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
        <Text as="p" display="block" type="supporting" color="secondary">
          {t('monitor.modelFingerprint.notice')}
        </Text>
      )}
    </VStack>
  )
}

function FingerprintFooter({ view, pending }: { view: FingerprintView; pending: boolean }) {
  const { close, setOpen } = view
  return (
    <LayoutFooter hasDivider>
      <HStack align="center" justify="between" width="100%" gap={3}>
        <HStack align="center" gap={1.5} aria-hidden="true">
          <Kbd keys="esc" />
          <Text as="span" type="supporting" color="secondary">
            {close}
          </Text>
        </HStack>
        <Button
          variant="secondary"
          size="sm"
          isDisabled={pending}
          label={close}
          onClick={() => setOpen(false)}
        />
      </HStack>
    </LayoutFooter>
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
      width="min(840px, calc(100dvw - 16px))"
      maxHeight="calc(100dvh - 16px)"
      padding={0}
    >
      <Layout
        header={<FingerprintHeader view={view} result={result} pending={pending} />}
        content={
          <LayoutContent isScrollable>
            <FingerprintBody
              view={view}
              pending={pending}
              failure={failure}
              retryFailure={retryFailure}
              result={result}
            />
          </LayoutContent>
        }
        footer={<FingerprintFooter view={view} pending={pending} />}
      />
    </Dialog>
  )
}
