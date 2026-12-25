import { Text } from '@astryxdesign/core'

import type { RequestLogDetailDto } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'

import type { ApiClientWithResponse } from '@shared/http/client'
import { DebugCaptureSection } from './DebugCaptureSection'
import type { useLogDetailDrawer } from './use-log-detail-drawer'
import {
  DrawerAttempts,
  DrawerFinal,
  DrawerHeader,
  DrawerSummary,
  DrawerUsage,
} from './log-detail-drawer-sections'
import type { DebugCaptureStatus } from '@shared/control/resources/debug-captures'

type T = (id: MessageId, values?: Record<string, string | number>) => string
type Drawer = ReturnType<typeof useLogDetailDrawer>

export interface LogDetailDrawerContentProps {
  log: RequestLogDetailDto
  open: boolean
  requestId: string | undefined
  selfScoped: boolean
  groupNames: Record<number, string> | undefined
  groupsLoaded: boolean | undefined
  providerUrls: Record<number, string> | undefined
  apiClient: ApiClientWithResponse
  locale: string
  t: T
  drawer: Drawer
  captureSessions: Parameters<typeof DebugCaptureSection>[0]['sessions']
  captureStatus: DebugCaptureStatus
  captureLoading: boolean
  captureFetchError: boolean
  onRefreshCapture: () => void
}

export function LogDetailDrawerContent({
  log,
  open,
  requestId,
  selfScoped,
  groupNames,
  groupsLoaded,
  providerUrls,
  apiClient,
  locale,
  t,
  drawer,
  captureSessions,
  captureStatus,
  captureLoading,
  captureFetchError,
  onRefreshCapture,
}: LogDetailDrawerContentProps) {
  return (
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
          loading={captureLoading}
          fetchError={captureFetchError}
          apiClient={apiClient}
          t={t}
          onRefresh={onRefreshCapture}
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
  )
}
