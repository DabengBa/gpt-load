import type { ReactNode } from 'react'
import {
  Badge,
  Button,
  Card,
  Collapsible,
  Divider,
  Grid,
  HStack,
  Heading,
  Icon,
  ProgressBar,
  ScrollableArea,
  Text,
  Tooltip,
  VStack,
  VisuallyHidden,
} from '@astryxdesign/core'
import { Info } from 'lucide-react'

import { toneToBadgeVariant, type FingerprintView } from './fingerprint-view-model'

function EvidenceHeader({ children }: { children: ReactNode }) {
  return (
    <HStack align="center" justify="between" wrap="wrap" gap={2} paddingBlock={2} paddingInline={3}>
      {children}
    </HStack>
  )
}

function FingerprintCandidatesCard({ view }: { view: FingerprintView }) {
  const { candidates, analysis, calibrated, scoreRange, lowestScore, t, score, percent, id } = view
  if (!(candidates.length > 0 && analysis)) return null
  return (
    <Card padding={0} aria-labelledby={id + '-candidates'}>
      <VStack gap={0}>
        <EvidenceHeader>
          <HStack align="center" wrap="wrap" gap={2}>
            <Heading level={3} id={id + '-candidates'}>
              {t('monitor.modelFingerprint.candidatesTitle')}
            </Heading>
            <Collapsible
              defaultIsOpen={false}
              trigger={
                <HStack
                  as="span"
                  align="center"
                  gap={1}
                  aria-label={t('monitor.modelFingerprint.rankingInfo')}
                >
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
        </EvidenceHeader>
        <Divider />
        <ScrollableArea
          label={t('monitor.modelFingerprint.candidatesTitle')}
          height={candidates.length > 5 ? 188 : undefined}
          padding={3}
        >
          <VStack as="ol" gap={2}>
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
                      <Text as="span" type="code" color={isTop ? 'accent' : 'secondary'}>
                        #{index + 1}
                      </Text>
                      <Text
                        as="span"
                        type="code"
                        weight={isTop ? 'semibold' : undefined}
                        maxLines={1}
                      >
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
                        content={t('monitor.modelFingerprint.rankingScore', {
                          score: candidateScore,
                        })}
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
        <EvidenceHeader>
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
        </EvidenceHeader>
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

export function FingerprintBento({ view }: { view: FingerprintView }) {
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
