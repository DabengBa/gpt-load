import * as stylex from '@stylexjs/stylex'
import { Button, Dialog, DialogHeader, Layout, LayoutContent, LayoutFooter } from '@astryxdesign/core'
import { useT } from '../../../app/i18n'
import { styles } from './scheduleViewStyles'

export function ScheduleNavigationDialog({ open, model, invalid, switchError, switchSaving, onStay, onDiscard, onSave }: { open: boolean; model: string; invalid: boolean; switchError: string; switchSaving: boolean; onStay: () => void; onDiscard: () => void; onSave: () => Promise<void> }) {
  const t = useT()
  return (
      <Dialog
        isOpen={open}
        onOpenChange={(open) => {
          if (!open && !switchSaving) onStay()
        }}
        width={460}
        purpose="form"
      >
        <Layout
          header={
            <DialogHeader
              title={t('monitor.schedule.detail.switchTitle')}
              subtitle={t('monitor.schedule.detail.switchDescription', {
                model: model,
              })}
              hasDivider
            />
          }
          content={
            <LayoutContent>
              {invalid && (
                <p {...stylex.props(styles.switchError)}>
                  {t('monitor.schedule.detail.invalidSwitch')}
                </p>
              )}
              {switchError !== '' && (
                <p role="alert" {...stylex.props(styles.switchError)}>
                  {switchError}
                </p>
              )}
            </LayoutContent>
          }
          footer={
            <LayoutFooter hasDivider xstyle={styles.switchFooter}>
              <Button
                variant="secondary"
                label={t('monitor.schedule.detail.stay')}
                isDisabled={switchSaving}
                onClick={() => onStay()}
              />
              <Button
                variant="secondary"
                label={t('monitor.schedule.detail.discardAndContinue')}
                isDisabled={switchSaving}
                onClick={onDiscard}
              />
              <Button
                variant="primary"
                label={t('monitor.schedule.detail.saveAndContinue')}
                isDisabled={switchSaving || invalid}
                isLoading={switchSaving}
                onClick={() => {
                  void onSave()
                }}
              />
            </LayoutFooter>
          }
        />
      </Dialog>
  )
}
