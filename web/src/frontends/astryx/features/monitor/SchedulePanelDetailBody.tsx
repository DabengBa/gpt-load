import { Banner, Button, EmptyState } from '@astryxdesign/core'
import { type JSX, type Ref } from 'react'
import type { ScheduleDrafts } from '@shared/routing/monitor-route'

import { SchedulePanelDetail } from './SchedulePanelDetail'
import type { SchedulePanelDetailHandle } from './SchedulePanelDetail'
import type { SchedulePanelLabels } from './SchedulePanel'
import type { SchedulePanelViewModel } from './SchedulePanelView'

interface DetailSelectionProps {
  selectedModel: string
  selectedIndexItem: SchedulePanelViewModel['selectedIndexItem']
  indexPending: boolean
  indexError: string
  indexItems: SchedulePanelViewModel['indexItems']
  labels: Partial<SchedulePanelLabels>
}

function detailSelection({
  selectedModel,
  selectedIndexItem,
  indexPending,
  indexError,
  indexItems,
  labels,
}: DetailSelectionProps): JSX.Element | null {
  if (selectedModel === '') {
    return indexItems.length > 0 ? <EmptyState title={labels.selectModel ?? ''} /> : null
  }
  if (!selectedIndexItem && !indexPending && !indexError) {
    return <EmptyState title={labels.noMatchingModels ?? labels.selectModel ?? ''} />
  }
  return null
}

interface SchedulePanelDetailBodyProps {
  ref?: Ref<SchedulePanelDetailHandle>
  priceError: string
  priceTarget: { groupID: number; modelID: string } | undefined
  labels: Partial<SchedulePanelLabels>
  selectedModel: string
  indexItems: SchedulePanelViewModel['indexItems']
  selectedIndexItem: SchedulePanelViewModel['selectedIndexItem']
  indexPending: boolean
  indexError: string
  model: SchedulePanelViewModel
  contextControl: JSX.Element
  drafts: ScheduleDrafts
  locale: string
  selectedRow: string | undefined
  sourceGroupId: number | undefined
  onDraftChange(drafts: ScheduleDrafts): void
  onRowChange(row: string | undefined): void
}

export function SchedulePanelDetailBody({
  ref,
  priceError,
  priceTarget,
  labels,
  selectedModel,
  indexItems,
  selectedIndexItem,
  indexPending,
  indexError,
  model,
  contextControl,
  drafts,
  locale,
  selectedRow,
  sourceGroupId,
  onDraftChange,
  onRowChange,
}: SchedulePanelDetailBodyProps): JSX.Element {
  const {
    detailData,
    detailRequest,
    detailPending,
    detailError,
    detailRefetchError,
    refreshDetail,
    handleSaved,
    handleRecovered,
    probeRow,
    probeRows,
    openPrice,
  } = model
  const placeholder = detailSelection({
    selectedModel,
    selectedIndexItem,
    indexPending,
    indexError,
    indexItems,
    labels,
  })
  return (
    <>
      {priceError && (
        <Banner
          status="error"
          title={priceError}
          endContent={
            <Button
              label={labels.retry ?? ''}
              onClick={() => {
                if (priceTarget) void openPrice(priceTarget.groupID, priceTarget.modelID)
              }}
            />
          }
        />
      )}
      {placeholder ??
        (selectedIndexItem && (
          <SchedulePanelDetail
            ref={ref}
            contextControl={contextControl}
            detail={detailData}
            loading={detailPending && detailData === undefined && Boolean(detailRequest)}
            error={detailRequest && detailData === undefined ? detailError : ''}
            stale={detailRefetchError}
            locale={locale}
            selectedRow={selectedRow}
            sourceGroupId={sourceGroupId}
            drafts={drafts}
            labels={labels.detail}
            onRefresh={() => void refreshDetail()}
            onSaved={(revision, clearDrafts) => void handleSaved(revision, clearDrafts)}
            onRecovered={(groupId, entryId) => void handleRecovered(groupId, entryId)}
            onProbe={probeRow}
            onProbeAll={probeRows}
            onDraftChange={onDraftChange}
            onRowChange={onRowChange}
            onOpenPrice={(groupID, modelID) => void openPrice(groupID, modelID)}
          />
        ))}
    </>
  )
}
