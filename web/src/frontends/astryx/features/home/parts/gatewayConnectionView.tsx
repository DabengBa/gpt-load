import * as stylex from '@stylexjs/stylex'
import { AlertDialog, Text } from '@astryxdesign/core'
import type { HomeBaseDto } from '@shared/control/resources/home'
import type { GatewayActionTarget } from '@shared/controllers/gateway-actions'
import { type CCSwitchTargetID, type GatewayClientID } from '@shared/domain/home/gateway-clients'
import { pagePath } from '@shared/routing/page-routes'
import type { useT } from '../../../app/i18n'
import { RouteLink } from '../../../app/route-link'
import { HomeSectionHeading } from '../home-chrome'
import { styles } from './gatewayConnectionStyles'
import { GatewayConnectionPanel } from './gatewayConnectionPanel'

type ClientField = { id: 'baseUrl' | 'apiKey'; value: string; secret?: boolean }

export interface GatewayConnectionViewProps {
  t: ReturnType<typeof useT>
  selectedAccessKeyID: number | null
  clientID: GatewayClientID
  selectedKey: HomeBaseDto['access_keys'][number] | null
  selectOptions: { value: string; label: string }[]
  selectedProtocolSet: Set<string>
  currentRequiredProtocol: string | undefined
  currentClient: (typeof import('@shared/domain/home/gateway-clients').gatewayClients)[number]
  ccSwitchTargetID: CCSwitchTargetID
  ccSwitchModel: string
  tightViewport: boolean
  selectedKeySupportsClient: boolean
  quickImportAvailable: boolean
  quickImportRequiresModel: boolean
  quickImportReady: boolean
  maskedSnippet: string
  clientFieldList: ClientField[]
  clientLabel: (id: GatewayClientID) => string
  selectedClientKind: (id: GatewayClientID) => string
  quickImportClientLabel: string
  configurationLanguage: string
  copyConfigurationLabel: string
  visibleFeedback: unknown
  feedbackMessage: string | null
  copySucceeded: (target: GatewayActionTarget) => boolean
  actionBusy: boolean
  confirmOpen: boolean
  copyFallbackDialog: React.ReactNode
  onSelectKey: (value: string) => void
  onClientChange: (id: GatewayClientID) => void
  onCopyKey: () => void
  onSelectCCSwitchTarget: (id: CCSwitchTargetID) => void
  onCcSwitchModelChange: (value: string) => void
  onCopyConfiguration: () => void
  onCopyField: (field: ClientField) => void
  onConfirmOpenChange: (open: boolean) => void
  onQuickImport: () => void
  selfScoped: boolean
}

export function GatewayConnectionView(props: GatewayConnectionViewProps) {
  const {
    t,
    selectedKey,
    feedbackMessage,
    clientID,
    quickImportClientLabel,
    actionBusy,
    confirmOpen,
    onConfirmOpenChange,
    onQuickImport,
    copyFallbackDialog,
  } = props
  return (
    <section aria-labelledby="gateway-connection-title">
      <HomeSectionHeading id="gateway-connection-title" title={t('home.ledger.connection.title')} />
      {selectedKey === null ? (
        <Text as="div" type="inherit" display="block" xstyle={styles.empty}>
          <Text as="p" display="block" xstyle={styles.emptyText}>
            {t('home.ledger.connection.noAccessKey')}
          </Text>
          {!props.selfScoped && (
            <RouteLink
              to={`${pagePath('settings')}?section=credentials`}
              {...stylex.props(styles.createLink)}
            >
              {t('home.ledger.connection.createAccessKey')}
            </RouteLink>
          )}
        </Text>
      ) : (
        <GatewayConnectionPanel {...props} />
      )}
      {feedbackMessage !== null && (
        <Text as="p" display="block" xstyle={styles.feedback} role="status">
          {feedbackMessage}
        </Text>
      )}
      {copyFallbackDialog}
      <AlertDialog
        isOpen={confirmOpen}
        onOpenChange={onConfirmOpenChange}
        title={t('home.ledger.connection.quickImportConfirmTitle', {
          client: quickImportClientLabel,
        })}
        description={t('home.ledger.connection.quickImportConfirmDescription', {
          client: quickImportClientLabel,
        })}
        cancelLabel={t('common.cancel')}
        actionLabel={t(
          clientID === 'cc-switch'
            ? 'home.ledger.connection.importAndEnable'
            : 'home.ledger.connection.openAndImport',
        )}
        actionVariant="primary"
        isActionLoading={actionBusy}
        onAction={onQuickImport}
      />
    </section>
  )
}
