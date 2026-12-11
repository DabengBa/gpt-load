import type { ModelProbeTargetDto } from '@shared/control/resources/model-probe'

type ProbeTarget = { groupId: number; modelId: string }
type ProbeScopes = {
  all: ModelProbeTargetDto[]
  enabled: ModelProbeTargetDto[]
  disabledGroupIds: number[]
}

export function createScheduleProbeActions({
  pendingProbe,
  setPendingProbe,
  probeScopes,
  setProbeScopeOpen,
  onProbe,
  onProbeAll,
}: {
  pendingProbe: ProbeTarget | null
  setPendingProbe: (target: ProbeTarget | null) => void
  probeScopes: ProbeScopes
  setProbeScopeOpen: (open: boolean) => void
  onProbe: (groupId: number, modelId: string, disabled: boolean) => void
  onProbeAll: (targets: ModelProbeTargetDto[], disabledGroupIds: number[]) => void
}) {
  // A disabled row still probes on explicit request, so it asks first.
  function requestProbe(groupId: number, modelId: string, disabled: boolean): void {
    if (!disabled) {
      onProbe(groupId, modelId, false)
      return
    }
    setPendingProbe({ groupId, modelId })
  }

  function confirmSingleProbe(): void {
    const target = pendingProbe
    setPendingProbe(null)
    if (target !== null) onProbe(target.groupId, target.modelId, true)
  }

  function handleSingleProbeOpen(value: boolean): void {
    if (!value) setPendingProbe(null)
  }

  function probeVisibleRows(): void {
    const { all, enabled } = probeScopes
    if (all.length === 0) return
    if (enabled.length === all.length) {
      onProbeAll(all, [])
      return
    }
    setProbeScopeOpen(true)
  }

  function confirmProbeAll(): void {
    const { all, disabledGroupIds } = probeScopes
    setProbeScopeOpen(false)
    onProbeAll(all, disabledGroupIds)
  }

  function confirmProbeEnabled(): void {
    const { enabled } = probeScopes
    setProbeScopeOpen(false)
    onProbeAll(enabled, [])
  }

  return {
    requestProbe,
    confirmSingleProbe,
    handleSingleProbeOpen,
    probeVisibleRows,
    confirmProbeAll,
    confirmProbeEnabled,
  }
}
