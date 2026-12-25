import { Badge, Card, HStack, Icon, StatusDot, Text, Tooltip, VStack } from '@astryxdesign/core'
import { FingerprintPattern } from 'lucide-react'

import type { ModelFingerprintResultDto } from '@shared/control/resources/fingerprint'

import {
  toneToBadgeVariant,
  toneToDotVariant,
  type FingerprintView,
  type Tone,
} from './fingerprint-view-model'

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
          {predictionFamily && <Badge variant="neutral" label={predictionFamily} />}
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

export function FingerprintVerdict({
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
