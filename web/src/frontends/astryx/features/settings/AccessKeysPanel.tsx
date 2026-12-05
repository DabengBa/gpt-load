import { AccessKeysPanelView } from './AccessKeysPanelView'
import { useAccessKeyPanel } from './use-access-key-panel'

export function AccessKeysPanel() {
  const state = useAccessKeyPanel()
  return <AccessKeysPanelView state={state} />
}
