import { type JSX, type Ref } from 'react'
import type { ScheduleDrafts } from '@shared/routing/monitor-route'

import { ContentPanel } from '../../components/ContentPanel'
import type { SchedulePanelDetailHandle } from './SchedulePanelDetail'
import type { SchedulePanelLabels } from './SchedulePanel'
import type { SchedulePanelViewModel } from './SchedulePanelView'
import { SchedulePanelDetailBody } from './SchedulePanelDetailBody'

export function SchedulePanelDetailArea({
  ref,
  labels,
  selectedRow,
  sourceGroupId,
  drafts,
  locale,
  contextControl,
  onDraftChange,
  onRowChange,
  model,
}: {
  ref?: Ref<SchedulePanelDetailHandle>
  labels: Partial<SchedulePanelLabels>
  selectedRow: string | undefined
  sourceGroupId: number | undefined
  drafts: ScheduleDrafts
  locale: string
  contextControl: JSX.Element
  onDraftChange: (drafts: ScheduleDrafts) => void
  onRowChange: (row: string | undefined) => void
  model: SchedulePanelViewModel
}): JSX.Element {
  const {
    selectedModel,
    selectedIndexItem,
    indexItems,
    indexPending,
    indexError,
    priceError,
    priceTarget,
  } = model
  return (
    <ContentPanel>
      <SchedulePanelDetailBody
        ref={ref}
        priceError={priceError}
        priceTarget={priceTarget}
        labels={labels}
        selectedModel={selectedModel}
        indexItems={indexItems}
        selectedIndexItem={selectedIndexItem}
        indexPending={indexPending}
        indexError={indexError}
        model={model}
        contextControl={contextControl}
        drafts={drafts}
        locale={locale}
        selectedRow={selectedRow}
        sourceGroupId={sourceGroupId}
        onDraftChange={onDraftChange}
        onRowChange={onRowChange}
      />
    </ContentPanel>
  )
}
