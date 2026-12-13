import { useQuery } from '@tanstack/react-query'
import { useIntl } from 'react-intl'

import type { ChannelDto } from '@shared/control/resources/channels'
import { requestLogDetailQueryOptions } from '@shared/control/resources/request-logs'

import { useStableLoading } from '../../app/collection-loading'
import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { DetailPanel } from '../../components/DetailPanel'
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
  const initialLoading = useStableLoading(open && detailQuery.isPending)
  const log = detailQuery.data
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
        <div data-testid="log-detail">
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
        </div>
      )}
    </DetailPanel>
  )
}
