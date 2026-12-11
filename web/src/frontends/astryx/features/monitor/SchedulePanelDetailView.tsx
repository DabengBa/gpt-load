import type { JSX, ReactNode } from 'react'

import type {
  ModelRouteScheduleDetailDto,
  ModelRouteScheduleEntryDto,
  ModelRouteScheduleGroupDto,
} from '@shared/control/resources/model-route-schedule'

import type { useT } from '../../app/i18n'
import type { SchedulePanelDetailLabels } from './schedule-panel-detail-types'
import { SchedulePanelDetailSections } from './SchedulePanelDetailSections'

export interface SchedulePanelDetailViewProps {
  t: ReturnType<typeof useT>
  text: (key: keyof SchedulePanelDetailLabels) => string
  contextControl: ReactNode
  detail: ModelRouteScheduleDetailDto | undefined
  loading: boolean
  error: string
  stale: boolean
  labels: Partial<SchedulePanelDetailLabels>
  selectedRow: string | undefined
  draftMap: Record<string, import('./schedule-detail-model').Draft>
  invalidInputs: Record<string, boolean>
  saveStatus: 'idle' | 'saved' | 'error'
  saveError: string
  pending: boolean
  recovering: string
  writeBlocks: ReadonlyMap<string, { kind: 'unknown' | 'refresh'; revision?: number }>

  probeScopes: {
    all: import('@shared/control/resources/model-probe').ModelProbeTargetDto[]
    enabled: import('@shared/control/resources/model-probe').ModelProbeTargetDto[]
  }
  probeScopeOpen: boolean
  pendingProbe: { groupId: number; modelId: string } | null
  menuRow: string | null
  observedLabel: string
  rows: { group: ModelRouteScheduleGroupDto; entry: ModelRouteScheduleEntryDto }[]
  scheduleTableRef: React.Ref<HTMLDivElement>
  dirty: boolean
  invalid: boolean
  setProbeScopeOpen: (open: boolean) => void
  setMenuRow: (row: string | null) => void
  onRefresh: () => void
  onRowChange: (row: string | undefined) => void
  discard: () => void
  save: () => void
  entryEnabled: (groupID: number, entry: ModelRouteScheduleEntryDto) => boolean
  shareValue: (groupID: number, entry: ModelRouteScheduleEntryDto) => number
  formatCount: (value: number) => string
  formatRate: (value: number) => string
  inputValue: (
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    field: import('./schedule-detail-model').EditableField,
  ) => string
  setInput: (
    groupID: number,
    entry: ModelRouteScheduleEntryDto,
    field: import('./schedule-detail-model').EditableField,
    value: string,
  ) => void
  entryReasoningValue: (groupID: number, entry: ModelRouteScheduleEntryDto) => string
  reasoningOptionsFor: (
    group: ModelRouteScheduleGroupDto,
    entry: ModelRouteScheduleEntryDto,
  ) => { value: string; label: string }[]
  setEntryReasoning: (groupID: number, entry: ModelRouteScheduleEntryDto, value: string) => void
  breakerRecoveryLabel: (entry: ModelRouteScheduleEntryDto) => string
  toggleEntryEnabled: (groupID: number, entry: ModelRouteScheduleEntryDto, next: boolean) => void
  recover: (groupID: number, entry: ModelRouteScheduleEntryDto) => void
  requestProbe: (groupId: number, modelId: string, disabled: boolean) => void
  confirmSingleProbe: () => void
  handleSingleProbeOpen: (open: boolean) => void
  probeVisibleRows: () => void
  confirmProbeAll: () => void
  confirmProbeEnabled: () => void
  onOpenPrice: ((groupId: number, modelId: string) => void) | undefined
}

export function SchedulePanelDetailView(props: SchedulePanelDetailViewProps): JSX.Element {
  return <SchedulePanelDetailSections {...props} />
}
