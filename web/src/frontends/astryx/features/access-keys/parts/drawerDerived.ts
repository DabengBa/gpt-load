import {
  isAccessKeyDrawerCreateOperationActive,
  isAccessKeyDrawerUnsavedDirty,
  type AccessKeyDrawerSnapshot,
} from '@shared/controllers/access-key-drawer'
import { isAccessKeyDraftDirty } from '@shared/domain/access-keys/access-key-patch'

export function drawerDerived(snapshot: AccessKeyDrawerSnapshot) {
  const createOperationActive = isAccessKeyDrawerCreateOperationActive(snapshot)
  return {
    editing: snapshot.base !== null,
    createOperationActive,
    formLocked:
      snapshot.pending ||
      snapshot.rotationPending ||
      createOperationActive ||
      snapshot.editReconciliation !== null,
    closeBlocked: snapshot.pending || snapshot.rotationPending,
    dirty: isAccessKeyDraftDirty(snapshot.draft, snapshot.base),
    unsavedDirty: isAccessKeyDrawerUnsavedDirty(snapshot),
  }
}
