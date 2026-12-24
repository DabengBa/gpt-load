import type { ReactNode, Ref } from 'react'
import type { ModelProbeTargetDto } from '@shared/control/resources/model-probe'
import type { ModelRouteScheduleDetailDto } from '@shared/control/resources/model-route-schedule'
import type { ScheduleDrafts } from '@shared/routing/monitor-route'

export interface SchedulePanelDetailLabels {
  title: string
  loading: string
  refresh: string
  stale: string
  observedAt?: string
  routeUnavailable: string
  group: string
  upstreamModel: string
  weight: string
  priority: string
  share: string
  status: string
  available: string
  cooldown: string
  blacklisted: string
  failures: string
  recover: string
  breakerRecovery: string
  breakerThreshold?: string
  breakerCooldown?: string
  cooldownUntil?: string
  scheduledReleaseAt?: string
  invalidValue: string
  derivedReadOnly: string
  save: string
  discard: string
  unsaved: string
  saved: string
  saveFailed: string
  conflict: string
  refreshToResolve: string
  recoverFailed: string
  noEntries: string
  unknownReason?: string
  reasonLabels?: Partial<Record<string, string>>

  toggleFailed?: string
  calls24h?: string
  successRate24h?: string
  group24h?: string
  callsSuccessRate?: string
  reasoning: string
  effectiveWeight?: string
  effectiveConcurrencyLimit?: string
  recoveryState?: string
  recoveryPhases?: Record<'0' | '1' | '2' | '3' | '4', string>
  recoveryCycle?: string
  recoveryOccupancy?: string
  inherit: string
}

export interface SchedulePanelDetailProps {
  ref?: Ref<SchedulePanelDetailHandle>
  contextControl?: ReactNode
  detail?: ModelRouteScheduleDetailDto
  loading?: boolean
  error?: string
  stale?: boolean
  labels?: Partial<SchedulePanelDetailLabels>
  locale?: string
  selectedRow?: string
  sourceGroupId?: number
  drafts?: ScheduleDrafts
  onRefresh: () => void
  onSaved: (snapshotRevision: number, clearDrafts: boolean) => void
  onRecovered: (groupId: number, entryId: string) => void
  onProbe: (groupId: number, modelId: string, disabled: boolean) => void
  onProbeAll: (targets: ModelProbeTargetDto[], disabledGroupIds: number[]) => void
  onOpenPrice: (groupId: number, modelId: string) => void
  onDraftChange: (drafts: ScheduleDrafts) => void
  onRowChange: (row: string | undefined) => void
}

export interface SchedulePanelDetailHandle {
  save: () => Promise<boolean>
  discard: () => void
  readonly invalid: boolean
  readonly pending: boolean
}
