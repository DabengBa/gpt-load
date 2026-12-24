import { Banner, Card, LayoutContent, Stack, Text } from '@astryxdesign/core'
import type { MessageId } from '@shared/i18n/message-ids'
import { CopyChip } from '@app/components/CopyChip'
import type { useT } from '../../../app/i18n'

export interface RotateDialogBodyProps {
  t: ReturnType<typeof useT>
  open: boolean
  feedbackKey: MessageId | ''
  failed: boolean
  refreshFailed: boolean
  hasResult: boolean
  displayKey: string
  hasRevealedKey: boolean
  keyID: number
  updatedAtMS: number
  onResolveKey: () => Promise<string>
}

export function RotateDialogBody({
  t,
  open,
  feedbackKey,
  failed,
  refreshFailed,
  hasResult,
  displayKey,
  hasRevealedKey,
  keyID,
  updatedAtMS,
  onResolveKey,
}: RotateDialogBodyProps) {
  return (
    <LayoutContent isScrollable>
      <Stack gap={3}>
        <Banner status="warning" title={t('accessKeys.rotate.impact')} />
        {feedbackKey !== '' && <Banner status="warning" title={t(feedbackKey)} />}
        {failed && <Banner status="error" title={t('accessKeys.rotate.failed')} />}
        {refreshFailed && <Banner status="warning" title={t('accessKeys.rotate.refreshFailed')} />}
        {hasResult && (
          <Card variant="muted" padding={3} aria-live="polite">
            <Stack gap={2}>
              <Text as="span" type="label" weight="semibold">
                {t(hasRevealedKey ? 'accessKeys.rotate.newKey' : 'accessKeys.rotate.currentKey')}
              </Text>
              {open && (
                <CopyChip
                  key={`${keyID}:${updatedAtMS}`}
                  value={displayKey}
                  label={t('accessKeys.copy')}
                  successLabel={t('common.copied')}
                  failureLabel={t('common.copyFailed')}
                  resolveValue={hasRevealedKey ? undefined : onResolveKey}
                />
              )}
              <Text as="span" type="supporting" color="secondary">
                {t(
                  hasRevealedKey ? 'accessKeys.rotate.newKeyHint' : 'accessKeys.rotate.replayedHint',
                )}
              </Text>
            </Stack>
          </Card>
        )}
      </Stack>
    </LayoutContent>
  )
}
