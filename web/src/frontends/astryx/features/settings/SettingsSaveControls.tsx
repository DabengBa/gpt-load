import {
  Button,
  Dialog,
  DialogHeader,
  Layout,
  LayoutContent,
  LayoutFooter,
  Stack,
  Text,
} from '@astryxdesign/core'
import type { Dispatch, SetStateAction } from 'react'

import { useT } from '../../app/i18n'
import { StickySaveBar } from '../../components/StickySaveBar'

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
              <Stack gap={1}>
                {changedLabels.map((label) => (
                  <Text key={label} as="p" type="body">
                    · {label}
                  </Text>
                ))}
              </Stack>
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
    <Stack gap={0.5}>
      <Text as="span" type="body" weight="semibold">
        {pending
          ? t('settings.saveState.saving')
          : dirty
            ? t('settings.dirtySummary', { count: changedLabels.length })
            : saved
              ? t('settings.saved')
              : t('settings.saveState.baseline')}
      </Text>
      <Text as="span" type="supporting" color="secondary">
        {pending
          ? t('settings.saveState.savingNote')
          : dirty
            ? changedLabels.join(', ')
            : saved
              ? t('settings.savedAt', { time: savedAtLabel })
              : t('settings.saveState.baselineNote')}
      </Text>
    </Stack>
  )
}
