import { useState } from 'react'
import type { useIntl } from 'react-intl'

import type { ModelProbeOutcome, ModelProbeResultDto } from '@shared/control/resources/model-probe'

import type { useT } from '../../app/i18n'
import type { ProbeGroup, ProbeLabels } from './ModelProbeDialogParts'

type ProbeT = ReturnType<typeof useT>
type ProbeIntl = ReturnType<typeof useIntl>

export function buildProbeGroups(results: readonly ModelProbeResultDto[]): ProbeGroup[] {
  const byId = new Map<
    number,
    { group_id: number; group_name: string; outcomes: ModelProbeOutcome[] }
  >()
  for (const result of results) {
    const entry = byId.get(result.group_id)
    if (entry) entry.outcomes.push(result.outcome)
    else
      byId.set(result.group_id, {
        group_id: result.group_id,
        group_name: result.group_name,
        outcomes: [result.outcome],
      })
  }
  return [...byId.values()].map(({ group_id, group_name, outcomes }) => ({
    group_id,
    group_name,
    outcome: outcomes.some((outcome) => outcome === 'failed')
      ? 'failed'
      : outcomes.every((outcome) => outcome === 'passed')
        ? 'passed'
        : 'inconclusive',
  }))
}

export function buildProbeLabels({
  t,
  intl,
  disabledGroupIds,
}: {
  t: ProbeT
  intl: ProbeIntl
  disabledGroupIds: readonly number[]
}): ProbeLabels {
  const disabledGroupIdSet = new Set(disabledGroupIds)
  return {
    t,
    intl,
    tone: (result) =>
      result.outcome === 'passed' ? 'success' : result.outcome === 'failed' ? 'danger' : 'warning',
    outcomeLabel: (result) => t(`monitor.modelProbe.outcome.${result.outcome}`),
    reasonLabel: (result) =>
      result.reason === null ? '' : t(`monitor.modelProbe.reason.${result.reason}`),
    nextStep: (result) =>
      result.outcome === 'passed'
        ? t('monitor.modelProbe.next.passed')
        : result.reason === 'no_schedulable_credential'
          ? t('monitor.modelProbe.next.credential')
          : result.reason === 'target_unavailable'
            ? t('monitor.modelProbe.next.target')
            : t('monitor.modelProbe.next.review'),
    routeModeLabel: (result) =>
      result.route_mode === null
        ? t('monitor.modelProbe.unknownValue')
        : t(`monitor.modelProbe.routeMode.${result.route_mode}`),
    groupLabel: (result) => (result.group_name === '' ? `#${result.group_id}` : result.group_name),
    isDisabledGroup: (result) => disabledGroupIdSet.has(result.group_id),
    groupToggleLabel: (groupId, groupName) =>
      `${groupName === '' ? `#${groupId}` : groupName}: ${t('monitor.modelProbe.toggle.title')}`,
  }
}

export function useProbeStateSync({
  open,
  pending,
  failed,
  results,
  initialized,
  setInitialized,
  setProposedEnabled,
  setConfirmRetry,
  currentEnabled,
}: {
  open: boolean
  pending: boolean
  failed: boolean
  results: readonly ModelProbeResultDto[]
  initialized: boolean
  setInitialized: (value: boolean) => void
  setProposedEnabled: (value: ReadonlyMap<number, boolean>) => void
  setConfirmRetry: (value: boolean) => void
  currentEnabled: (groupId: number) => boolean
}): void {
  const [wasOpen, setWasOpen] = useState(open)
  if (wasOpen !== open) {
    setWasOpen(open)
    if (open) setInitialized(false)
    else {
      setProposedEnabled(new Map())
      setConfirmRetry(false)
    }
  }
  const [wasPending, setWasPending] = useState(pending)
  if (wasPending !== pending) {
    setWasPending(pending)
    if (pending) {
      setInitialized(false)
      setProposedEnabled(new Map())
    }
  }
  if (open && !pending && !failed && results.length > 0 && !initialized) {
    const next = new Map<number, boolean>()
    for (const result of results) next.set(result.group_id, currentEnabled(result.group_id))
    setProposedEnabled(next)
    setInitialized(true)
  }
}
