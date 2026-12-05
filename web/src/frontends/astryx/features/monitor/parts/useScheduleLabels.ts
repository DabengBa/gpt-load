import { useMemo } from 'react'
import type { MessageId } from '@shared/i18n/message-ids'
import { useT } from '../../../app/i18n'
import type { SchedulePanelLabels } from '../SchedulePanel'

const scheduleReasonCodes = [
  'access_key_disabled',
  'access_key_expired',
  'protocol_filtered',
  'model_filtered',
  'model_required_by_filter',
  'operation_unsupported',
  'native_route_required',
  'no_route_target',
  'group_disabled',
  'group_filtered',
  'no_available_group',
  'no_credentials',
  'credential_blacklisted',
  'credential_cooldown',
  'credential_not_allowed',
  'no_available_credential',
  'entry_disabled',
  'entry_blacklisted',
  'entry_cooldown',
  'entry_weight_zero',
  'tier_demoted',
] as const


export function useScheduleLabels(): SchedulePanelLabels {
  const t = useT()
  return useMemo<SchedulePanelLabels>(
    () => ({
      model: t('monitor.schedule.panel.model'),
      selectModel: t('monitor.schedule.panel.selectModel'),
      noMatchingModels: t('monitor.schedule.panel.noMatchingModels'),
      noModels: t('monitor.schedule.panel.noModels'),
      importModels: t('shell.import'),
      loadingOptions: t('monitor.schedule.panel.loadingOptions'),
      contextRequired: t('monitor.schedule.panel.contextRequired'),
      kicker: t('monitor.schedule.panel.kicker'),
      contextReady: t('monitor.schedule.panel.contextReady'),
      context: t('monitor.schedule.panel.context'),
      retry: t('monitor.schedule.panel.retry'),
      indexFailed: t('monitor.schedule.panel.indexFailed'),
      detailFailed: t('monitor.schedule.panel.detailFailed'),
      detail: {
        title: t('monitor.schedule.detail.title'),
        loading: t('monitor.schedule.detail.loading'),
        refresh: t('monitor.schedule.detail.refresh'),
        stale: t('monitor.schedule.detail.stale'),
        observedAt: t('monitor.schedule.detail.observedAt'),
        routeUnavailable: t('monitor.schedule.detail.routeUnavailable'),
        group: t('monitor.schedule.detail.group'),
        upstreamModel: t('monitor.schedule.detail.upstreamModel'),
        weight: t('monitor.schedule.detail.weight'),
        priority: t('monitor.schedule.detail.priority'),
        share: t('monitor.schedule.detail.share'),
        status: t('monitor.schedule.detail.status'),
        available: t('monitor.schedule.detail.available'),
        cooldown: t('monitor.schedule.detail.cooldown'),
        blacklisted: t('monitor.schedule.detail.blacklisted'),
        failures: t('monitor.schedule.detail.failures'),
        recover: t('monitor.schedule.detail.recover'),
        breakerRecovery: t('monitor.schedule.detail.breakerRecovery'),
        breakerThreshold: t('monitor.schedule.detail.breakerThreshold'),
        breakerCooldown: t('monitor.schedule.detail.breakerCooldown'),
        invalidValue: t('monitor.schedule.detail.invalidValue'),
        derivedReadOnly: t('monitor.schedule.detail.derivedReadOnly'),
        save: t('monitor.schedule.detail.save'),
        discard: t('monitor.schedule.detail.discard'),
        unsaved: t('monitor.schedule.detail.unsaved'),
        saved: t('monitor.schedule.detail.saved'),
        saveFailed: t('monitor.schedule.detail.saveFailed'),
        conflict: t('monitor.schedule.detail.conflict'),
        refreshToResolve: t('monitor.schedule.detail.refreshToResolve'),
        recoverFailed: t('monitor.schedule.detail.recoverFailed'),
        noEntries: t('monitor.schedule.detail.noEntries'),
        unknownReason: t('monitor.schedule.detail.unknownReason'),

        reasonLabels: Object.fromEntries(
          scheduleReasonCodes.map((code) => [
            code,
            t(`monitor.schedule.reasons.${code}` as MessageId),
          ]),
        ),
      },
    }),
    [t],
  )

}
