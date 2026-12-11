import { useMemo } from 'react'
import type { ModelProbeTargetDto } from '@shared/control/resources/model-probe'
import type { ModelRouteScheduleDetailDto } from '@shared/control/resources/model-route-schedule'
import { draftKey, rowKey, scheduleRows, type Draft } from './schedule-detail-model'

export function useScheduleRowProjection(
  rows: ReturnType<typeof scheduleRows>,
  detail: ModelRouteScheduleDetailDto | undefined,
  draftMap: Record<string, Draft>,
  optimisticEnabled: ReadonlyMap<string, boolean>,
  hasScheduleDraft: boolean,
) {
  // Batch scope is exactly what is on screen: the same rows the table renders,
  // deduplicated to (group, model) targets. Disabled groups are split out so
  // the operator decides whether to spend an upstream call on a group that is
  // not serving traffic.
  const probeScopes = useMemo(() => {
    const all: ModelProbeTargetDto[] = []
    const enabled: ModelProbeTargetDto[] = []
    const disabledGroupIds = new Set<number>()
    const seen = new Set<string>()
    for (const { group, entry } of rows) {
      const key = `${group.group_id}:${entry.model_id}`
      if (seen.has(key)) continue
      seen.add(key)
      const target = { group_id: group.group_id, model: entry.model_id }
      all.push(target)
      if (group.enabled) enabled.push(target)
      else disabledGroupIds.add(group.group_id)
    }
    return { all, enabled, disabledGroupIds: [...disabledGroupIds] }
  }, [rows])

  const previewShares = useMemo(() => {
    const result = new Map<string, number>()
    if (detail === undefined || !hasScheduleDraft) return result
    const candidates = detail.groups.flatMap((group) =>
      group.entries.map((entry) => {
        const draft = draftMap[draftKey(group.group_id, entry.entry_id)]
        return {
          group,
          entry,
          weight: draft?.weight ?? entry.weight,
          priority: draft?.priority ?? entry.priority,
        }
      }),
    )
    const totals = new Map<number, number>()
    for (const candidate of candidates) {
      const key = rowKey(candidate.group.group_id, candidate.entry.entry_id)
      const enabled = optimisticEnabled.get(key) ?? candidate.entry.enabled
      if (enabled && candidate.group.enabled) {
        totals.set(candidate.priority, (totals.get(candidate.priority) ?? 0) + candidate.weight)
      }
    }
    for (const candidate of candidates) {
      const key = rowKey(candidate.group.group_id, candidate.entry.entry_id)
      const enabled = optimisticEnabled.get(key) ?? candidate.entry.enabled
      const total = totals.get(candidate.priority) ?? 0
      result.set(
        key,
        enabled && candidate.group.enabled && total > 0 ? Math.max(0, candidate.weight) / total : 0,
      )
    }
    return result
  }, [detail, draftMap, optimisticEnabled, hasScheduleDraft])

  return { probeScopes, previewShares }
}
