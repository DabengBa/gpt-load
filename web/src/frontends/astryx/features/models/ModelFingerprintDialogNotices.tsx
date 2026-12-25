import { Banner, Button, HStack, Spinner, Text, VStack } from '@astryxdesign/core'

import type {
  FingerprintRunFailure,
  ModelFingerprintResultDto,
} from '@shared/control/resources/fingerprint'
import type { FingerprintView } from './fingerprint-view-model'

export function FingerprintNotices({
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
