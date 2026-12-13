import type { CredentialValidationData } from '@shared/control/resources/groups'
import type { GroupOptionDto } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'

import type { TValues } from '../../../app/i18n'

type Translate = (id: MessageId, values?: TValues) => string

export function computeExistingGroupSubmitState({
  payloadLocked,
  pending,
  selectedGroup,
  selectedChannel,
  summaryCredentialConfigured,
  summaryError,
  summaryFetching,
  credential,
  completed,
  credentials,
  selectedGroupName,
  t,
}: {
  payloadLocked: boolean
  pending: boolean
  selectedGroup: GroupOptionDto | null
  selectedChannel: unknown
  summaryCredentialConfigured: boolean | undefined
  summaryError: boolean
  summaryFetching: boolean
  credential: string | null
  completed: boolean
  credentials: string
  selectedGroupName: string | undefined
  t: Translate
}) {
  const summaryReady = summaryCredentialConfigured === false && !summaryError && !summaryFetching
  return {
    canSubmit:
      !payloadLocked &&
      !pending &&
      selectedGroup !== null &&
      selectedChannel !== null &&
      summaryReady &&
      credential !== null,
    dirty: !completed && credentials !== '',
    actionSummary: selectedGroupName
      ? t('import.existing.actionSummary', { name: selectedGroupName })
      : t('import.existing.actionSelectTarget'),
  }
}

export function buildExistingGroupSubmissionErrorMessage(
  credentialValidation: CredentialValidationData | null,
  errorKey: string,
  t: Translate,
): string {
  if (credentialValidation) {
    return t('import.credentials.validation', {
      entry: credentialValidation.entry,
      field: credentialValidation.field,
      reason: t(
        `import.credentials.validationReasons.${credentialValidation.reason_code}` as MessageId,
      ),
    })
  }
  return errorKey ? t(errorKey as MessageId) : ''
}
