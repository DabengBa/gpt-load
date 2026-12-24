import { Text } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import { useIntl } from 'react-intl'
import { useMemo } from 'react'

import type { ChannelDto } from '@shared/control/resources/channels'
import { healthQueryOptions } from '@shared/control/resources/health'
import { requestLogDetailQueryOptions } from '@shared/control/resources/request-logs'
import {
  debugCapturesQueryOptions,
  deriveDebugCaptureStatus,
} from '@shared/control/resources/debug-captures'

import { useStableLoading } from '../../app/collection-loading'
import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { DetailPanel } from '../../components/DetailPanel'
import { DebugCaptureSection } from './DebugCaptureSection'
import { useLogDetailDrawer } from './use-log-detail-drawer'
import {
  DrawerAttempts,
  DrawerError,
  DrawerFinal,
  DrawerHeader,
  DrawerSkeleton,
  DrawerSummary,
  DrawerUsage,
} from './log-detail-drawer-sections'

export interface LogDetailDrawerProps {
  open: boolean
  requestId: string | undefined
  selfScoped?: boolean
  groupNames?: Record<number, string>
  groupsLoaded?: boolean
  providerUrls?: Record<number, string>
  channels?: Record<string, ChannelDto>
  onOpenChange: (open: boolean) => void
}

/** Classic LogDetailDrawer.vue — the ledger-style request log detail drawer. */
export function LogDetailDrawer({
  open,
  requestId,
  selfScoped = false,
  groupNames,
  groupsLoaded,
  providerUrls,
  channels,
  onOpenChange,
}: LogDetailDrawerProps) {
  const t = useT()
  const { locale } = useIntl()
  const { apiClient } = useAppServices()
  const detailQuery = useQuery(requestLogDetailQueryOptions(apiClient, requestId))
  const validAttemptSequences = useMemo(
    () =>
      detailQuery.data?.attempts
        .map((attempt) => attempt.sequence)
        .filter((sequence) => sequence > 0) ?? [],
    [detailQuery.data],
  )
  const captureQuery = useQuery(
    debugCapturesQueryOptions(
      apiClient,
      open ? requestId : undefined,
      { validAttemptSequences },
      !selfScoped,
    ),
  )
  const initialLoading = useStableLoading(open && detailQuery.isPending)
  const log = detailQuery.data
  const captureSessions = captureQuery.data?.items ?? []
  const healthQuery = useQuery(
    healthQueryOptions(
      apiClient,
      undefined,
      open &&
        !selfScoped &&
        captureQuery.data !== undefined &&
        captureSessions.length === 0 &&
        !captureQuery.isError,
    ),
  )
  const captureStatus = deriveDebugCaptureStatus({
    sessions: captureSessions,
    captureEnabled: healthQuery.data?.debug_capture.enabled,
    unavailable: captureQuery.isError,
  })
  const drawer = useLogDetailDrawer({
    open,
    requestId,
    log,
    selfScoped,
    groupNames,
    groupsLoaded,
    channels,
    apiClient,
    locale,
    t,
  })

  return (
    // isOpen toggles rather than unmounting: Dialog's close path runs the
    // invoker focus restore only when the element transitions to closed.
    <DetailPanel
      isOpen={open}
      onOpenChange={onOpenChange}
      title={t('monitor.logs.drawer.title')}
      subtitle={drawer.drawerDescription}
      width="wide"
    >
      {(open && detailQuery.isPending) || initialLoading ? (
        <DrawerSkeleton initialLoading={initialLoading} t={t} />
      ) : detailQuery.isError || log === undefined ? (
        <DrawerError t={t} onRetry={() => void detailQuery.refetch()} />
      ) : (
        <Text as="div" type="inherit" display="block" data-testid="log-detail">
          <DrawerHeader log={log} t={t} />
          <DrawerSummary
            log={log}
            selfScoped={selfScoped}
            keyReasonText={drawer.keyReasonText}
            keyReasonLabel={drawer.keyReasonLabel}
            keyReasonCode={drawer.keyReasonCode}
            requestErrorCode={drawer.requestErrorCode}
            errorMessageExpanded={drawer.errorMessageExpanded}
            setErrorMessageExpanded={drawer.setErrorMessageExpanded}
          />
          {!selfScoped && (
            <DrawerFinal
              log={log}
              open={open}
              requestId={requestId}
              providerUrls={providerUrls}
              t={t}
              finalGroupName={drawer.finalGroupName}
              finalChannel={drawer.finalChannel}
              groupDeleted={drawer.groupDeleted}
              groupResolved={drawer.groupResolved}
              revealsCredential={drawer.revealsCredential}
              resolveCredentialCopyValue={drawer.resolveCredentialCopyValue}
              finalAttempt={drawer.finalAttempt}
              labels={drawer.labels}
            />
          )}
          <DrawerUsage log={log} selfScoped={selfScoped} t={t} locale={locale} cost={drawer.cost} />
          {!selfScoped && (
            <DebugCaptureSection
              sessions={captureSessions}
              status={captureStatus}
              loading={captureQuery.isFetching || healthQuery.isFetching}
              fetchError={captureQuery.isError}
              apiClient={apiClient}
              t={t}
              onRefresh={() => {
                void captureQuery.refetch()
                void healthQuery.refetch()
              }}
            />
          )}
          {!selfScoped && (
            <DrawerAttempts
              log={log}
              selfScoped={selfScoped}
              t={t}
              providerUrls={providerUrls}
              groupNames={groupNames}
              groupsLoaded={groupsLoaded}
              channelDefinition={drawer.cost.channelDefinition}
              attemptReasonText={drawer.attemptReasonText}
              attemptReasonLabel={drawer.attemptReasonLabel}
              attemptErrorCodeNeedsDetails={drawer.attemptErrorCodeNeedsDetails}
              expandedAttemptErrorMessages={drawer.expandedAttemptErrorMessages}
              toggleAttemptErrorMessage={drawer.toggleAttemptErrorMessage}
              labels={drawer.labels}
              isFinalAttempt={drawer.isFinalAttempt}
              showAttemptOperation={drawer.showAttemptOperation}
            />
          )}
        </Text>
      )}
    </DetailPanel>
  )
}
