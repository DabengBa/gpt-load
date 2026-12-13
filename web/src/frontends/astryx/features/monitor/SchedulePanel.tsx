import './SchedulePanel.css'
import { type JSX, type Ref } from 'react'

import type { ScheduleDrafts } from '@shared/routing/monitor-route'

import type { SchedulePanelDetailHandle, SchedulePanelDetailLabels } from './SchedulePanelDetail'
import { SchedulePanelView } from './SchedulePanelView'
import { useSchedulePanelModel } from './useSchedulePanelModel'

export interface SchedulePanelLabels {
  model: string
  selectModel: string
  noMatchingModels?: string
  noModels?: string
  importModels?: string
  loadingOptions: string
  contextRequired: string
  kicker?: string
  contextReady?: string
  context?: string
  retry?: string
  indexFailed?: string
  detailFailed?: string
  detail?: Partial<SchedulePanelDetailLabels>
}

export type SchedulePanelHandle = SchedulePanelDetailHandle

export interface SchedulePanelProps {
  ref?: Ref<SchedulePanelHandle>
  externalModel?: string
  selectedRow?: string
  sourceGroupId?: number
  drafts?: ScheduleDrafts
  labels?: Partial<SchedulePanelLabels>
  locale?: string
  onChangeContext(context: { externalModel?: string }): void
  onDraftChange(drafts: ScheduleDrafts): void
  onRowChange(row: string | undefined): void
  onSaved(snapshotRevision: number, clearDrafts: boolean): void
  onRecovered(groupId: number, entryId: string): void
  onOpenPrice(priceID: number): void
}

export function SchedulePanel(props: SchedulePanelProps): JSX.Element {
  const model = useSchedulePanelModel(props)
  return <SchedulePanelView {...props} model={model} />
}
