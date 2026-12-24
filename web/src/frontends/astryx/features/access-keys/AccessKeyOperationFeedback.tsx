import { Banner, Stack } from '@astryxdesign/core'

import { useT } from '../../app/i18n'
import type { MessageId } from '@shared/i18n/message-ids'

export function AccessKeyOperationFeedback({
  failed,
  editNotApplied,
  mutationFeedbackKey,
}: {
  failed: boolean
  editNotApplied: boolean
  mutationFeedbackKey: string
}) {
  const t = useT()
  if (!failed && mutationFeedbackKey === '') return null
  return (
    <Stack gap={2}>
      {failed && (
        <Banner
          status="error"
          title={t(
            editNotApplied ? 'accessKeys.drawer.editNotApplied' : 'accessKeys.drawer.saveFailed',
          )}
        />
      )}
      {mutationFeedbackKey !== '' && (
        <Banner status="warning" title={t(mutationFeedbackKey as MessageId)} />
      )}
    </Stack>
  )
}
