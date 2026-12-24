import * as stylex from '@stylexjs/stylex'
import { Button, Text } from '@astryxdesign/core'
import { type JSX, type KeyboardEvent, type RefObject } from 'react'

import type { ModelProbeTargetDto } from '@shared/control/resources/model-probe'
import type {
  ModelRouteScheduleDetailDto,
  ModelRouteScheduleDetailRequest,
  ModelRouteScheduleIndexItemDto,
} from '@shared/control/resources/model-route-schedule'
import type { useT } from '../../app/i18n'
import { useModelProbe } from '../models/use-model-probe'
import { ModelProbeDialog } from '../models/ModelProbeDialog'
import { SchedulePanelDetailArea } from './SchedulePanelDetailArea'
import { SchedulePanelFilterBar, CompactModelSelector } from './SchedulePanelFilterBar'
import type { SchedulePanelProps } from './SchedulePanel'

const styles = stylex.create({
  detail: { minWidth: 0, display: 'grid', alignContent: 'start', gap: '16px' },
  panel: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 1fr)',
      '@media (min-width: 1440px)': '180px minmax(0, 1fr)',
    },
    minWidth: 0,
    gap: 'var(--space-3)',
  },
})

type ProbeState = ReturnType<typeof useModelProbe>

export interface SchedulePanelViewModel {
  t: ReturnType<typeof useT>
  selectedModel: string
  selectedIndexItem: ModelRouteScheduleIndexItemDto | undefined
  indexItems: ModelRouteScheduleIndexItemDto[]
  filteredModels: ModelRouteScheduleIndexItemDto[]
  indexPending: boolean
  indexError: string
  detailData: ModelRouteScheduleDetailDto | undefined
  detailRequest: ModelRouteScheduleDetailRequest | undefined
  detailPending: boolean
  detailError: string
  detailRefetchError: boolean
  modelListID: string
  modelOptionsRef: RefObject<HTMLDivElement | null>
  selectorOpen: boolean
  search: string
  priceError: string
  priceTarget: { groupID: number; modelID: string } | undefined
  probe: ProbeState
  probeDisabledGroupIds: number[]
  setSelectorOpen: (open: boolean) => void
  setSearch: (value: string) => void
  setModel: (value: string) => void
  refreshIndex: () => void
  refreshDetail: () => void
  moveModelFocus: (event: KeyboardEvent<HTMLElement>, index?: number) => void
  retryPrice: () => void
  viewProbeLog: (logID: string) => void
  handleSaved: (revision: number, clearDrafts: boolean) => void
  handleRecovered: (groupID: number, entryID: string) => void
  probeRow: (groupID: number, modelID: string, disabled: boolean) => void
  probeRows: (targets: ModelProbeTargetDto[], disabledGroupIds: number[]) => void
  openPrice: (groupID: number, modelID: string) => void
}

export function SchedulePanelView({
  ref,
  selectedRow,
  sourceGroupId,
  drafts = {},
  labels = {},
  locale = 'en-US',
  onDraftChange,
  onRowChange,
  model,
}: SchedulePanelProps & { model: SchedulePanelViewModel }): JSX.Element {
  const {
    t,
    selectedModel,
    selectedIndexItem,
    indexItems,
    filteredModels,
    indexPending,
    indexError,
    modelListID,
    modelOptionsRef,
    selectorOpen,
    search,
    probe,
    probeDisabledGroupIds,
    setSelectorOpen,
    setSearch,
    setModel,
    refreshIndex,
    moveModelFocus,
    viewProbeLog,
  } = model

  const listProps = {
    labels,
    selectedModel,
    selectedIndexItem,
    indexItems,
    filteredModels,
    indexPending,
    indexError,
    modelListID,
    modelOptionsRef,
    selectorOpen,
    search,
    setSelectorOpen,
    setSearch,
    setModel,
    refreshIndex,
    moveModelFocus,
  }
  const filterBar = <SchedulePanelFilterBar {...listProps} />
  const contextControl = <CompactModelSelector {...listProps} />

  return (
    <section
      {...stylex.props(styles.panel)}
      data-testid="schedule-panel"
      aria-label={labels.model ?? ''}
    >
      {filterBar}
      <Text as="div" type="inherit" display="block" xstyle={styles.detail}>
        {!probe.open && probe.targets.length > 0 && (
          <Button
            variant="secondary"
            size="sm"
            label={t('monitor.modelProbe.viewLast')}
            onClick={probe.reopen}
          />
        )}
        <SchedulePanelDetailArea
          ref={ref}
          labels={labels}
          selectedRow={selectedRow}
          sourceGroupId={sourceGroupId}
          drafts={drafts}
          locale={locale}
          contextControl={contextControl}
          onDraftChange={onDraftChange}
          onRowChange={onRowChange}
          model={model}
        />
      </Text>
      <ModelProbeDialog
        open={probe.open}
        pending={probe.pending}
        failed={probe.failed}
        stopped={probe.stopped}
        results={probe.results}
        disabledGroupIds={probeDisabledGroupIds}
        total={probe.total}
        completed={probe.completed}
        applying={true}
        hideGroupControls={true}
        onOpenChange={(open) => {
          if (!open) probe.close()
        }}
        onStop={probe.stop}
        onRetry={() => void probe.start(probe.targets, { disabledGroupIds: probeDisabledGroupIds })}
        onViewLog={viewProbeLog}
      />
    </section>
  )
}
