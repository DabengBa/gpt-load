import type { AccessKeyCollectionStatus } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'

export const statusFilterIds: Record<AccessKeyCollectionStatus, MessageId> = {
  active: 'accessKeys.collection.status.active',
  disabled: 'accessKeys.collection.status.disabled',
}
