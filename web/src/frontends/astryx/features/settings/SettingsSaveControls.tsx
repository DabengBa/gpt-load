import { Button, Dialog, DialogHeader, Layout, LayoutContent, LayoutFooter, VStack, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import type { Dispatch, SetStateAction } from 'react'

import { useT } from '../../app/i18n'
import { StickySaveBar } from '../../components/StickySaveBar'
import { styles } from './parts/settingsViewStyles'

interface SettingsSaveControlsProps {
  discardDialogOpen: boolean
  setDiscardDialogOpen: Dispatch<SetStateAction<boolean>>
  changedLabels: string[]
  confirmDiscard: () => void
  ready: boolean
  dirty: boolean
  pending: boolean
  failed: boolean
  saved: boolean
  saveBarError: string
  savedAtLabel: string
  operationLocked: boolean
  valid: boolean
  requestDiscard: () => void
  handleSaveAll: () => Promise<void>
}

export function SettingsSaveControls({
  discardDialogOpen,
  setDiscardDialogOpen,
  changedLabels,
  confirmDiscard,
  ready,
  dirty,
  pending,
  failed,
  saved,
  saveBarError,
  savedAtLabel,
  operationLocked,
  valid,
  requestDiscard,
  handleSaveAll,
}: SettingsSaveControlsProps) {
  const t = useT()
  return (
    <>
      <Dialog isOpen={discardDialogOpen} onOpenChange={setDiscardDialogOpen} width={440}>
        <Layout
          header={
            <DialogHeader
              title={t('settings.discardConfirm.title')}
              subtitle={t('settings.discardConfirm.description')}
              onOpenChange={setDiscardDialogOpen}
              hasDivider
            />
          }
          content={
            <LayoutContent isScrollable>
              <VStack as="ul" xstyle={styles.discardList}>
                {changedLabels.map((label) => (
                  <VStack as="li" key={label}>
                    {label}
                  </VStack>
                ))}
              </VStack>
            </LayoutContent>
          }
          footer={
            <LayoutFooter hasDivider>
              <Button
                variant="secondary"
                size="sm"
                label={t('settings.discardConfirm.cancel')}
                onClick={() => setDiscardDialogOpen(false)}
              />
              <Button
                variant="destructive"
                size="sm"
                label={t('settings.discardConfirm.confirm')}
                onClick={confirmDiscard}
              />
            </LayoutFooter>
          }
        />
      </Dialog>

      {ready && (
        <StickySaveBar
          appearance="ledger"
          alwaysVisible
          dirty={dirty}
          pending={pending}
          status={failed ? 'error' : saved ? 'saved' : 'idle'}
          error={saveBarError}
          xstyle={styles.saveBar}
          statusContent={
            <SaveStatusContent {...{ pending, dirty, saved, changedLabels, savedAtLabel }} />
          }
          actions={
            <>
              <Button
                variant="ghost"
                size="sm"
                label={t('settings.discard')}
                isDisabled={!dirty || operationLocked}
                onClick={requestDiscard}
              />
              <Button
                variant="primary"
                size="sm"
                label={t('settings.save')}
                isLoading={pending}
                isDisabled={!dirty || !valid || operationLocked}
                onClick={() => void handleSaveAll()}
              />
            </>
          }
        />
      )}
    </>
  )
}

function SaveStatusContent({
  pending,
  dirty,
  saved,
  changedLabels,
  savedAtLabel,
}: Pick<
  SettingsSaveControlsProps,
  'pending' | 'dirty' | 'saved' | 'changedLabels' | 'savedAtLabel'
>) {
  const t = useT()
  return (
    <Text as="span" type="inherit" xstyle={styles.statusStack}>
      <strong {...stylex.props(styles.statusStrong)}>
        {pending
          ? t('settings.saveState.saving')
          : dirty
            ? t('settings.dirtySummary', { count: changedLabels.length })
            : saved
              ? t('settings.saved')
              : t('settings.saveState.baseline')}
      </strong>
      <Text as="span" type="inherit" xstyle={styles.statusDetail}>
        {pending
          ? t('settings.saveState.savingNote')
          : dirty
            ? changedLabels.join(', ')
            : saved
              ? t('settings.savedAt', { time: savedAtLabel })
              : t('settings.saveState.baselineNote')}
      </Text>
    </Text>
  )
}
