import type { ModelRouteScheduleDetailDto } from '@shared/control/resources/model-route-schedule'

export function contextKey(value: ModelRouteScheduleDetailDto): string {
    return JSON.stringify([value.protocol, value.external_model, value.operation])
  }

export function sameToggleTarget(
    baseline: ModelRouteScheduleDetailDto,
    observed: ModelRouteScheduleDetailDto,
    groupID: number,
    entryID: string,
    ownEnabled: boolean | undefined,
  ): boolean {
    if (contextKey(baseline) !== contextKey(observed)) return false
    const beforeGroup = baseline.groups.find((group) => group.group_id === groupID)
    const afterGroup = observed.groups.find((group) => group.group_id === groupID)
    const before = beforeGroup?.entries.find((entry) => entry.entry_id === entryID)
    const after = afterGroup?.entries.find((entry) => entry.entry_id === entryID)
    if (!beforeGroup || !afterGroup || !before || !after) return false
    return (
      beforeGroup.channel_id === afterGroup.channel_id &&
      beforeGroup.enabled === afterGroup.enabled &&
      before.model_id === after.model_id &&
      before.alias === after.alias &&
      (ownEnabled ?? before.enabled) === after.enabled &&
      before.weight === after.weight &&
      before.priority === after.priority &&
      before.concurrency_limit === after.concurrency_limit &&
      before.reasoning.configured === after.reasoning.configured &&
      before.circuit_breaker.configured.blacklist_threshold ===
        after.circuit_breaker.configured.blacklist_threshold &&
      before.circuit_breaker.configured.cooldown_seconds ===
        after.circuit_breaker.configured.cooldown_seconds
    )
  }
