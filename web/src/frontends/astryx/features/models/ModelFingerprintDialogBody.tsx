import { Button, HStack, Kbd, LayoutFooter, Text, VStack } from '@astryxdesign/core'

import type {
  FingerprintRunFailure,
  ModelFingerprintResultDto,
} from '@shared/control/resources/fingerprint'
import type { FingerprintView } from './fingerprint-view-model'
import { FingerprintNotices } from './ModelFingerprintDialogNotices'
import { FingerprintVerdict } from './ModelFingerprintDialogVerdict'
import { FingerprintBento } from './ModelFingerprintDialogEvidence'
import { FingerprintChallenges } from './ModelFingerprintDialogChallenges'

export function FingerprintBody({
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

export function FingerprintFooter({ view, pending }: { view: FingerprintView; pending: boolean }) {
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
