import { Banner, Button, Code, Stack } from '@astryxdesign/core'

import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../../app/i18n'

export interface ImportOperationNoticeProps {
  messageKey: MessageId | ''
  resourceIdentity: string
  canRetry: boolean
  canAbandon: boolean
  pending: boolean
  onRetry: () => void
  onAbandon: () => void
}

export function ImportOperationNotice({
  messageKey,
  resourceIdentity,
  canRetry,
  canAbandon,
  pending,
  onRetry,
  onAbandon,
}: ImportOperationNoticeProps) {
  const t = useT()
  if (!messageKey) return null
  return (
    <Banner
      status="warning"
      role="status"
      aria-live="polite"
      title={t(messageKey)}
      description={resourceIdentity ? <Code>{resourceIdentity}</Code> : undefined}
      endContent={
        <Stack direction="horizontal" align="center" gap={2}>
          {!resourceIdentity && (
            <Button
              variant="secondary"
              label={t('import.operation.checkResult')}
              isDisabled={!canRetry}
              isLoading={pending}
              onClick={onRetry}
            />
          )}
          <Button
            variant="ghost"
            label={t('import.operation.abandon')}
            isDisabled={!canAbandon || pending}
            onClick={onAbandon}
          />
        </Stack>
      }
    />
  )
}
