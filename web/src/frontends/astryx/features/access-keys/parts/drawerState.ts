import { areAccessKeyCostLimitRulesValid } from '@shared/domain/access-keys/access-key-patch'
import type { MessageId } from '@shared/i18n/message-ids'

import type { useAccessKeyDrawerController } from '../use-access-key-drawer'
import { scopeBlockerAnchor } from './drawerScope'

type Snapshot = ReturnType<typeof useAccessKeyDrawerController>['snapshot']

export function saveBlockerKeyFor(
  snapshot: Snapshot,
  derived: {
    createOperationActive: boolean
    dirty: boolean
  },
  nameTouched: boolean,
  scopeSaveBlockerKey: MessageId | '',
  valid: boolean,
): MessageId | '' {
  const { draft } = snapshot
  let key: MessageId | '' = ''
  if (snapshot.pending) key = 'accessKeys.drawer.saveBlockedPending'
  else if (!snapshot.editReconciliation && !derived.createOperationActive) {
    if (draft.name.trim().length === 0) {
      key = derived.dirty || nameTouched ? 'accessKeys.drawer.saveBlockedName' : ''
    } else if (!Number.isSafeInteger(draft.rpm_limit) || draft.rpm_limit < 0) {
      key = 'accessKeys.drawer.saveBlockedRPM'
    } else if (!areAccessKeyCostLimitRulesValid(draft.costLimitRules)) {
      key = 'accessKeys.drawer.saveBlockedCostLimits'
    } else if (scopeSaveBlockerKey) key = scopeSaveBlockerKey
    else if (!valid) key = 'accessKeys.drawer.saveBlockedInvalid'
    else if (!derived.dirty) key = 'accessKeys.drawer.saveBlockedNoChanges'
  }
  return key
}

export function mutationFeedbackKeyFor(snapshot: Snapshot): MessageId | '' {
  if (snapshot.mutationState === 'idle') return ''
  if (snapshot.editReconciliation) {
    return snapshot.mutationState === 'reconciling'
      ? 'accessKeys.drawer.editReconciling'
      : 'accessKeys.drawer.editIndeterminate'
  }
  return snapshot.mutationState === 'reconciling'
    ? 'accessKeys.drawer.saveReconciling'
    : 'accessKeys.drawer.saveIndeterminate'
}

export type BlockerAnchor = 'name' | 'rpm' | 'costLimits' | 'scope' | null

export function blockerAnchorFor(key: MessageId | ''): BlockerAnchor {
  if (!key) return null
  if (key === 'accessKeys.drawer.saveBlockedName') return 'name'
  if (key === 'accessKeys.drawer.saveBlockedRPM') return 'rpm'
  if (key === 'accessKeys.drawer.saveBlockedCostLimits') return 'costLimits'
  return scopeBlockerAnchor(key)
}
