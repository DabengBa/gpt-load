import { Dialog, Layout, LayoutContent } from '@astryxdesign/core'
import { useId } from 'react'
import { useIntl } from 'react-intl'

import type {
  FingerprintRunFailure,
  ModelFingerprintResultDto,
} from '@shared/control/resources/fingerprint'

import { useT } from '../../app/i18n'
import { FingerprintBody, FingerprintFooter } from './ModelFingerprintDialogBody'
import { FingerprintHeader } from './ModelFingerprintDialogHeader'
import { createFingerprintView } from './fingerprint-view-model'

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
