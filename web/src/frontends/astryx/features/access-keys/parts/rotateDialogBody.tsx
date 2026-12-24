import * as stylex from '@stylexjs/stylex'
import { Banner, LayoutContent, Text } from '@astryxdesign/core'
import type { MessageId } from '@shared/i18n/message-ids'
import { CopyChip } from '@app/components/CopyChip'
import type { useT } from '../../../app/i18n'
import { styles } from './rotateDialogStyles'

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
      <Text as="div" type="inherit" display="block" xstyle={styles.body}>
        <Banner status="warning" title={t('accessKeys.rotate.impact')} />
        {feedbackKey !== '' && <Banner status="warning" title={t(feedbackKey)} />}
        {failed && <Banner status="error" title={t('accessKeys.rotate.failed')} />}
        {refreshFailed && <Banner status="warning" title={t('accessKeys.rotate.refreshFailed')} />}
        {hasResult && (
          <Text as="div" type="inherit" display="block" xstyle={styles.result} aria-live="polite">
            <strong {...stylex.props(styles.resultLabel)}>
              {t(hasRevealedKey ? 'accessKeys.rotate.newKey' : 'accessKeys.rotate.currentKey')}
            </strong>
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
            <small {...stylex.props(styles.resultHint)}>
              {t(
                hasRevealedKey ? 'accessKeys.rotate.newKeyHint' : 'accessKeys.rotate.replayedHint',
              )}
            </small>
          </Text>
        )}
      </Text>
    </LayoutContent>
  )
}
