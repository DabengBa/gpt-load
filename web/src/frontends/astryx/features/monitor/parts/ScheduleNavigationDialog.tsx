import {
  Button,
  Dialog,
  DialogHeader,
  Layout,
  LayoutContent,
  LayoutFooter,
  Text,
} from '@astryxdesign/core'
import { useT } from '../../../app/i18n'
import { styles } from './scheduleViewStyles'

export function ScheduleNavigationDialog({
  open,
  model,
  invalid,
  switchError,
  switchSaving,
  onStay,
  onDiscard,
  onSave,
}: {
  open: boolean
  model: string
  invalid: boolean
  switchError: string
  switchSaving: boolean
  onStay: () => void
  onDiscard: () => void
  onSave: () => Promise<void>
}) {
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
              <Text as="p" display="block" xstyle={styles.switchError}>
                {t('monitor.schedule.detail.invalidSwitch')}
              </Text>
            )}
            {switchError !== '' && (
              <Text as="p" display="block" role="alert" xstyle={styles.switchError}>
                {switchError}
              </Text>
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
