import {
  Badge,
  Button,
  Card,
  Code,
  Divider,
  HStack,
  Heading,
  StatusDot,
  Text,
  Tooltip,
  VStack,
  VisuallyHidden,
} from '@astryxdesign/core'

import type { ModelFingerprintResultDto } from '@shared/control/resources/fingerprint'
import {
  toneToBadgeVariant,
  toneToDotVariant,
  type FingerprintView,
} from './fingerprint-view-model'

export function FingerprintChallenges({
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
        <HStack
          align="center"
          justify="between"
          wrap="wrap"
          gap={2}
          paddingBlock={2}
          paddingInline={3}
        >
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
                <HStack
                  align="center"
                  justify="between"
                  wrap="wrap"
                  gap={3}
                  paddingBlock={2}
                  paddingInline={3}
                >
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
                    <Badge variant={toneToBadgeVariant[tone]} label={statusText} data-tone={tone} />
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
                        <VisuallyHidden>
                          {t('monitor.modelFingerprint.challenge.noLog')}
                        </VisuallyHidden>
                      ) : (
                        <Button
                          variant="ghost"
                          size="sm"
                          label={log}
                          onClick={() => onViewLog(logId)}
                        />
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
