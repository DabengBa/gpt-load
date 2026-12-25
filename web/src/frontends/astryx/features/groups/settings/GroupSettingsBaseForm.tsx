import { Stack } from '@astryxdesign/core'

import { useT } from '../../../app/i18n'
import type { BaseFormProps } from './GroupSettingsBaseFormTypes'
import { BaseFormGrid, BaseFormHeader } from './GroupSettingsBaseFormParts'

export function GroupSettingsBaseForm(props: BaseFormProps) {
  const t = useT()
  if (props.section !== 'general') return null

  return (
    <Stack
      as="section"
      id={props.connectionPanelOpen ? 'settings-connection-panel' : 'settings-general'}
      gap={props.unified ? 0 : 2}
    >
      <BaseFormHeader props={props} t={t} />
      <BaseFormGrid props={props} t={t} />
    </Stack>
  )
}
