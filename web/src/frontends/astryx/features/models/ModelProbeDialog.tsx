import * as stylex from '@stylexjs/stylex'
import { AlertDialog, Dialog, DialogHeader, Layout, LayoutContent } from '@astryxdesign/core'
import { useState } from 'react'
import { useIntl } from 'react-intl'

import type { ModelProbeResultDto } from '@shared/control/resources/model-probe'

import { useT } from '../../app/i18n'
import { styles } from './model-probe-dialog-styles'
import { buildProbeLabels, buildProbeGroups, useProbeStateSync } from './ModelProbeDialogUtils'
import {
  ProbeBanners,
  ProbeConclusion,
  ProbeFooter,
  ProbeResultRows,
  ProbeToggleSection,
  type ProbeGroup,
} from './ModelProbeDialogParts'

interface ModelProbeDialogProps {
  open: boolean
  pending: boolean
  failed: boolean
  stopped: boolean
  results: readonly ModelProbeResultDto[]
  total: number
  completed: number
  onOpenChange: (open: boolean) => void
  onStop: () => void
  onRetry: () => void
  onViewLog: (logId: string) => void
  disabledGroupIds: readonly number[]
  groupEnabledById?: ReadonlyMap<number, boolean>
  applying: boolean
  hideGroupControls?: boolean
  onApplyEnabled?: (changes: Map<number, boolean>) => void
}

export function ModelProbeDialog({
  open,
  pending,
  failed,
  stopped,
  results,
  disabledGroupIds,
  completed,
  total,
  groupEnabledById,
  applying,
  hideGroupControls = false,
  onOpenChange,
  onStop,
  onRetry,
  onViewLog,
  onApplyEnabled,
}: ModelProbeDialogProps) {
  const t = useT()
  const intl = useIntl()

  const detail = total === 1 && results.length === 1 ? results[0] : undefined
  const summary = { passed: 0, failed: 0, inconclusive: 0 }
  for (const result of results) summary[result.outcome] += 1

  const [proposedEnabled, setProposedEnabled] = useState<ReadonlyMap<number, boolean>>(
    () => new Map(),
  )
  const [initialized, setInitialized] = useState(false)
  const [confirmRetry, setConfirmRetry] = useState(false)

  const currentEnabled = (groupId: number) => groupEnabledById?.get(groupId) ?? true
  useProbeStateSync({
    open,
    pending,
    failed,
    results,
    initialized,
    setInitialized,
    setProposedEnabled,
    setConfirmRetry,
    currentEnabled,
  })

  const groups: ProbeGroup[] = buildProbeGroups(results)

  const changes = new Map<number, boolean>()
  for (const [id, value] of proposedEnabled) {
    if (value !== currentEnabled(id)) changes.set(id, value)
  }
  const hasChanges = changes.size > 0

  const setOpen = (next: boolean) => onOpenChange(next)
  const labels = buildProbeLabels({
    t,
    intl,
    disabledGroupIds,
  })

  const setProposed = (groupId: number, value: boolean) => {
    const next = new Map(proposedEnabled)
    next.set(groupId, value)
    setProposedEnabled(next)
  }
  const enablePassedGroups = () => {
    const next = new Map(proposedEnabled)
    for (const result of results) if (result.outcome === 'passed') next.set(result.group_id, true)
    setProposedEnabled(next)
  }
  const disableNotPassedGroups = () => {
    const next = new Map(proposedEnabled)
    for (const result of results) {
      if (result.outcome !== 'passed') next.set(result.group_id, false)
    }
    setProposedEnabled(next)
  }
  const resetProposedGroups = () => {
    const next = new Map<number, boolean>()
    for (const group of groups) next.set(group.group_id, currentEnabled(group.group_id))
    setProposedEnabled(next)
  }
  const apply = () => {
    if (applying || changes.size === 0) return
    onApplyEnabled?.(new Map(changes))
  }

  return (
    <>
      <Dialog isOpen={open} onOpenChange={setOpen} width={720} maxHeight="calc(100dvh - 36px)">
        <Layout
          header={
            <DialogHeader
              title={t('monitor.modelProbe.title')}
              subtitle={t('monitor.modelProbe.description')}
              onOpenChange={setOpen}
              hasDivider
            />
          }
          content={
            <LayoutContent isScrollable>
              <div {...stylex.props(styles.body)}>
                <ProbeBanners
                  labels={labels}
                  pending={pending}
                  failed={failed}
                  stopped={stopped}
                  results={results}
                  total={total}
                  completed={completed}
                  summary={summary}
                />
                {detail !== undefined ? (
                  <ProbeConclusion labels={labels} detail={detail} onViewLog={onViewLog} />
                ) : results.length > 0 ? (
                  <ProbeResultRows labels={labels} results={results} onViewLog={onViewLog} />
                ) : null}
                {!hideGroupControls && total > 1 && !pending && results.length > 0 && !failed && (
                  <ProbeToggleSection
                    labels={labels}
                    groups={groups}
                    proposedEnabled={proposedEnabled}
                    applying={applying}
                    hasChanges={hasChanges}
                    enablePassedGroups={enablePassedGroups}
                    disableNotPassedGroups={disableNotPassedGroups}
                    resetProposedGroups={resetProposedGroups}
                    setProposed={setProposed}
                    apply={apply}
                  />
                )}
              </div>
            </LayoutContent>
          }
          footer={
            <ProbeFooter
              t={t}
              pending={pending}
              total={total}
              stopped={stopped}
              disabledGroupIds={disabledGroupIds}
              onStop={onStop}
              onRetry={onRetry}
              setOpen={setOpen}
              setConfirmRetry={setConfirmRetry}
            />
          }
        />
      </Dialog>
      <AlertDialog
        isOpen={open && confirmRetry}
        onOpenChange={setConfirmRetry}
        title={t('monitor.modelProbe.disabledConfirm.title')}
        description={t('monitor.modelProbe.disabledConfirm.description')}
        cancelLabel={t('monitor.modelProbe.disabledConfirm.cancel')}
        actionLabel={t('monitor.modelProbe.disabledConfirm.confirm')}
        actionVariant="primary"
        onAction={() => {
          setConfirmRetry(false)
          onRetry()
        }}
      />
    </>
  )
}
