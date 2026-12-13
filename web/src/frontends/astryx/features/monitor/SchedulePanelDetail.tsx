import { type JSX } from 'react'
import { SchedulePanelDetailView } from './SchedulePanelDetailView'
import type { SchedulePanelDetailProps } from './schedule-panel-detail-types'
import { useSchedulePanelDetailModel } from './useSchedulePanelDetailModel'
export type {
  SchedulePanelDetailLabels,
  SchedulePanelDetailProps,
  SchedulePanelDetailHandle,
} from './schedule-panel-detail-types'

export function SchedulePanelDetail(props: SchedulePanelDetailProps): JSX.Element {
  const model = useSchedulePanelDetailModel(props)
  return <SchedulePanelDetailView {...model} />
}
