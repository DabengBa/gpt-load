import { Banner, Button } from '@astryxdesign/core'
import type { PendingAccessKeyCreateOperation } from '@shared/domain/access-keys/access-key-create-operation'
import type { PendingAccessKeyEditOperation } from '@shared/domain/access-keys/access-key-edit-operation'
import type { PendingAccessKeyRotateOperation } from '@shared/domain/access-keys/access-key-rotate-operation'
import { useT } from '../../app/i18n'

interface AccessKeyOperationNoticesProps {
  createOperation: PendingAccessKeyCreateOperation | null
  editOperation: PendingAccessKeyEditOperation | null
  rotateOperation: PendingAccessKeyRotateOperation | null
  checkCreateOperation: () => void
  checkEditOperation: () => void
  checkRotateOperation: () => void
}

export function AccessKeyOperationNotices({
  createOperation,
  editOperation,
  rotateOperation,
  checkCreateOperation,
  checkEditOperation,
  checkRotateOperation,
}: AccessKeyOperationNoticesProps) {
  const t = useT()
  return (
    <>
      {createOperation && (
        <Banner
          status="warning"
          title={t(
            createOperation.state === 'reconciling'
              ? 'accessKeys.operation.reconciling'
              : 'accessKeys.operation.indeterminate',
          )}
          endContent={
            <Button
              variant="secondary"
              size="sm"
              label={t('accessKeys.operation.checkResult')}
              onClick={() => checkCreateOperation()}
            />
          }
        />
      )}
      {editOperation && (
        <Banner
          status="warning"
          title={t(
            editOperation.state === 'reconciling'
              ? 'accessKeys.operation.editReconciling'
              : 'accessKeys.operation.editIndeterminate',
            { name: editOperation.patch.name ?? editOperation.base.name },
          )}
          endContent={
            <Button
              variant="secondary"
              size="sm"
              label={t('accessKeys.operation.checkResult')}
              onClick={() => checkEditOperation()}
            />
          }
        />
      )}
      {rotateOperation && (
        <Banner
          status="warning"
          title={t(
            rotateOperation.state === 'reconciling'
              ? 'accessKeys.operation.rotateReconciling'
              : 'accessKeys.operation.rotateIndeterminate',
            { name: rotateOperation.base.name },
          )}
          endContent={
            <Button
              variant="secondary"
              size="sm"
              label={t('accessKeys.operation.checkResult')}
              onClick={() => checkRotateOperation()}
            />
          }
        />
      )}
    </>
  )
}
