import { AlertDialog, Button } from '@astryxdesign/core'
import { useQueryClient } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { useState } from 'react'

import type { ChannelListDto } from '@shared/control/resources/channels'
import type { ModelFingerprintTargetDto } from '@shared/control/resources/fingerprint'
import {
  invalidateGroupSettingsDependents,
  updateGroupSettings,
} from '@shared/control/resources/groups'
import { enabledDataProtocols, type ProtocolValue } from '@shared/control/protocols'
import type { ModelProbeTargetDto } from '@shared/control/resources/model-probe'
import { isFingerprintDialogOpen } from '@shared/domain/models/fingerprint-run'
import type { ModelDraftItem } from '@shared/domain/groups/models/model-diff'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { ModelFingerprintDialog } from '../../models/ModelFingerprintDialog'
import { ModelProbeDialog } from '../../models/ModelProbeDialog'
import { useModelFingerprint } from '../../models/use-model-fingerprint'
import { useModelProbe } from '../../models/use-model-probe'

const nativeDataProbeProtocols = new Set<ProtocolValue>([
  'openai-embeddings',
  'gemini-embeddings',
  'rerank',
])
const enabledDataProtocolSet = new Set<ProtocolValue>(enabledDataProtocols)

// The backend derives the fingerprint challenge route from the channel's probe
// contract, and a challenge needs generated text. A channel therefore declares
// fingerprint support exactly when its declared probe route is one of the
// generative probe protocols.
const fingerprintProbeProtocols = new Set<ProtocolValue>([
  'openai-completions',
  'openai-responses',
  'anthropic',
  'gemini',
])

export function useGroupModelProbe({
  groupId,
  channelId,
  enabled,
  channels,
  savedModelIDByKey,
}: {
  groupId: number
  channelId: string
  enabled: boolean
  channels: ChannelListDto | undefined
  savedModelIDByKey: Map<number, string>
}) {
  const t = useT()
  const { apiClient, toast } = useAppServices()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const probe = useModelProbe()
  const fingerprint = useModelFingerprint()

  // Only a channel whose probe route is a generative protocol declares a
  // fingerprint challenge route; the button itself never probes upstream.
  const supportsModelFingerprint =
    channels?.items
      .find(({ channel_id }) => channel_id === channelId)
      ?.routes.some(
        (route) =>
          route.operation === 'probe' && fingerprintProbeProtocols.has(route.client_protocol),
      ) ?? false

  // In-flight guard for the probe's "apply enabled" action. Drives the dialog's
  // controlled `applying` prop and must be reset before returning on every path.
  const [probeApplying, setProbeApplying] = useState(false)
  // The enabled state for the only group this tab controls. `enabled` is the
  // single source of truth for the enabled initial value (default true).
  const groupEnabledById = new Map<number, boolean>([[groupId, enabled]])
  const [probeProtocol, setProbeProtocol] = useState<ProtocolValue | ''>('')
  const nativeProbeProtocols = new Set(
    (channels?.items.find(({ channel_id }) => channel_id === channelId)?.routes ?? [])
      .filter((route) => route.operation === 'probe' && route.route_mode === 'native')
      .map((route) => route.client_protocol)
      .filter(
        (value): value is ProtocolValue =>
          enabledDataProtocolSet.has(value) && nativeDataProbeProtocols.has(value),
      ),
  )
  const probeProtocolOptions = [
    { value: '', label: t('monitor.modelProbe.defaultProtocol') },
    ...[...nativeProbeProtocols].map((value) => ({
      value,
      label: t(
        value === 'gemini-embeddings'
          ? 'monitor.modelProbe.protocols.geminiEmbeddings'
          : value === 'openai-embeddings'
            ? 'monitor.modelProbe.protocols.openaiEmbeddings'
            : 'monitor.modelProbe.protocols.rerank',
      ),
    })),
  ]

  // Only a saved, unrenamed row identifies a model that is compiled into the route
  // targets; probing a draft would return a meaningless target_unavailable.
  function probeRowTarget(item: ModelDraftItem): ModelProbeTargetDto | null {
    const id = item.id.trim()
    if (id === '' || savedModelIDByKey.get(item.key) !== id) return null
    return {
      group_id: groupId,
      model: id,
      ...(probeProtocol ? { protocol: probeProtocol } : {}),
    }
  }

  // Fingerprint detection has no protocol override: the backend executes the
  // challenges through the target's own route, and only a saved row identifies
  // a compiled route target.
  function fingerprintRowTarget(item: ModelDraftItem): ModelFingerprintTargetDto | null {
    const id = item.id.trim()
    if (id === '' || savedModelIDByKey.get(item.key) !== id) return null
    return { group_id: groupId, model: id }
  }

  const [pendingProbe, setPendingProbe] = useState<ModelProbeTargetDto | null>(null)

  // A disabled group still serves a probe on explicit request, but it asks first so
  // the upstream call is never a surprise.
  function probeRow(item: ModelDraftItem): void {
    const target = probeRowTarget(item)
    if (target === null) return
    if (enabled) {
      void probe.start([target])
      return
    }
    setPendingProbe(target)
  }

  function confirmProbe(): void {
    const target = pendingProbe
    setPendingProbe(null)
    if (target !== null) void probe.start([target], { disabledGroupIds: [target.group_id] })
  }

  function viewProbeLog(logId: string): void {
    void navigate({
      to: pagePath('logs'),
      search: { selected_request_id: logId },
    })
  }

  function fingerprintRow(item: ModelDraftItem): void {
    const target = fingerprintRowTarget(item)
    if (target === null) return
    void fingerprint.start(target)
  }

  function retryFingerprint(): void {
    const target = fingerprint.run.target
    if (target !== null) void fingerprint.start(target)
  }

  // Persist the probe's proposed enabled changes per group and invalidate the
  // affected group representations. Keeps the dialog open on failure so the user
  // can retry; never reports success unless every write settled.
  async function onApplyProbeEnabled(changes: Map<number, boolean>): Promise<void> {
    setProbeApplying(true)
    const results = await Promise.allSettled(
      [...changes.entries()].map(async ([targetGroupId, next]) => {
        await updateGroupSettings(apiClient, targetGroupId, { enabled: next })
        await invalidateGroupSettingsDependents(queryClient, targetGroupId)
      }),
    )
    const ok = results.every((result) => result.status === 'fulfilled')
    setProbeApplying(false)
    if (ok) {
      toast.show({
        message: t('monitor.modelProbe.toggle.applied', { count: changes.size }),
        tone: 'success',
      })
      probe.close()
    } else {
      toast.show({ message: t('monitor.modelProbe.toggle.applyFailed'), tone: 'danger' })
    }
  }

  const dialogs = (
    <>
      {!probe.open && probe.targets.length > 0 && (
        <Button
          variant="secondary"
          size="sm"
          label={t('monitor.modelProbe.viewLast')}
          onClick={probe.reopen}
        />
      )}
      <ModelProbeDialog
        open={probe.open}
        pending={probe.pending}
        failed={probe.failed}
        stopped={probe.stopped}
        results={probe.results}
        groupEnabledById={groupEnabledById}
        applying={probeApplying}
        disabledGroupIds={enabled ? [] : [groupId]}
        total={probe.total}
        completed={probe.completed}
        onOpenChange={(open) => {
          if (!open) probe.close()
        }}
        onStop={probe.stop}
        onRetry={() =>
          void probe.start(probe.targets, { disabledGroupIds: enabled ? [] : [groupId] })
        }
        onViewLog={viewProbeLog}
        onApplyEnabled={onApplyProbeEnabled}
      />
      <ModelFingerprintDialog
        open={isFingerprintDialogOpen(fingerprint.run)}
        pending={fingerprint.run.status === 'running' || fingerprint.run.status === 'retrying'}
        failure={fingerprint.run.status === 'failed' ? fingerprint.run.failure : null}
        retryFailure={fingerprint.run.status === 'retry_failed' ? fingerprint.run.failure : null}
        result={fingerprint.run.result}
        onOpenChange={(open) => {
          if (!open) fingerprint.close()
        }}
        onRetry={retryFingerprint}
        onRetryChallenge={(challengeId) => {
          const result = fingerprint.run.result
          if (result?.run_id == null) return
          void fingerprint.retryChallenge({
            group_id: result.group_id,
            model: result.model,
            run_id: result.run_id,
            challenge_id: challengeId,
          })
        }}
        onViewLog={viewProbeLog}
      />
      <AlertDialog
        isOpen={pendingProbe !== null}
        onOpenChange={(open) => {
          if (!open) setPendingProbe(null)
        }}
        title={t('monitor.modelProbe.disabledConfirm.title')}
        description={t('monitor.modelProbe.disabledConfirm.description')}
        cancelLabel={t('monitor.modelProbe.disabledConfirm.cancel')}
        actionLabel={t('monitor.modelProbe.disabledConfirm.confirm')}
        onAction={confirmProbe}
      />
    </>
  )

  return {
    dialogs,
    supportsModelFingerprint,
    nativeProbeProtocols,
    probeProtocolOptions,
    probeProtocol,
    setProbeProtocol,
    probePending: probe.pending,
    probeRowTarget,
    probeRow,
    fingerprintRowTarget,
    fingerprintRunning: fingerprint.run.status === 'running',
    fingerprintRow,
  }
}
