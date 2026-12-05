import type { ComponentProps } from 'react'
import * as stylex from '@stylexjs/stylex'
import { ContentPanel } from '../../components/ContentPanel'
import { BrowserAccessSection } from './BrowserAccessSection'
import { ConnectionSection } from './ConnectionSection'
import { DataMaintenanceSection } from './DataMaintenanceSection'
import { ReliabilitySection } from './ReliabilitySection'
import { RoutingSection } from './RoutingSection'
import { styles } from './parts/settingsViewStyles'

type RoutingProps = ComponentProps<typeof RoutingSection>
type ConnectionProps = ComponentProps<typeof ConnectionSection>
type BrowserProps = ComponentProps<typeof BrowserAccessSection>
interface SettingsEditorsProps {
  base: RoutingProps['base']
  draft: RoutingProps['draft']
  disabled: RoutingProps['disabled']
  publish: RoutingProps['publish']
  proxyMode: ConnectionProps['proxyMode']
  proxyEndpoint: ConnectionProps['proxyEndpoint']
  setProxyMode: ConnectionProps['onProxyModeChange']
  setProxyEndpoint: ConnectionProps['onProxyEndpointChange']
  browserAccessEditorRevision: BrowserProps['resetKey']
  setBrowserAccessValid: BrowserProps['onValidChange']
  setHeaderRulesValid: BrowserProps['onHeaderRulesValidChange']
  setCorsValid: BrowserProps['onCorsValidChange']
  setResponseHeaderRulesValid: BrowserProps['onResponseRulesValidChange']
  setHeaderRulesInvalidEdits: BrowserProps['onHeaderRulesInvalidEditsChange']
  setResponseRulesInvalidEdits: BrowserProps['onResponseRulesInvalidEditsChange']
}

export function SettingsEditors({
  base,
  draft,
  disabled,
  publish,
  proxyMode,
  proxyEndpoint,
  setProxyMode,
  setProxyEndpoint,
  browserAccessEditorRevision,
  setBrowserAccessValid,
  setHeaderRulesValid,
  setCorsValid,
  setResponseHeaderRulesValid,
  setHeaderRulesInvalidEdits,
  setResponseRulesInvalidEdits,
}: SettingsEditorsProps) {
  return (
    <>
      <div {...stylex.props(styles.fullWidth)}>
        <ContentPanel>
          <RoutingSection {...{ base, draft, disabled }} publish={publish} />
        </ContentPanel>
      </div>
      <div {...stylex.props(styles.contentSection)}>
        <ContentPanel>
          <ConnectionSection
            {...{ base, draft, disabled }}
            publish={publish}
            proxy={base.settings.values.proxy_config}
            proxyMode={proxyMode}
            proxyEndpoint={proxyEndpoint}
            onProxyModeChange={setProxyMode}
            onProxyEndpointChange={setProxyEndpoint}
          />
        </ContentPanel>
      </div>
      <div {...stylex.props(styles.contentSection)}>
        <ContentPanel>
          <ReliabilitySection {...{ base, draft, disabled }} publish={publish} />
        </ContentPanel>
      </div>
      <div {...stylex.props(styles.contentSection, styles.fullWidth)}>
        <ContentPanel>
          <BrowserAccessSection
            {...{ base, draft, disabled }}
            publish={publish}
            resetKey={browserAccessEditorRevision}
            onValidChange={setBrowserAccessValid}
            onHeaderRulesValidChange={setHeaderRulesValid}
            onCorsValidChange={setCorsValid}
            onResponseRulesValidChange={setResponseHeaderRulesValid}
            onHeaderRulesInvalidEditsChange={setHeaderRulesInvalidEdits}
            onResponseRulesInvalidEditsChange={setResponseRulesInvalidEdits}
          />
        </ContentPanel>
      </div>
      <div {...stylex.props(styles.contentSection, styles.fullWidth)}>
        <ContentPanel>
          <DataMaintenanceSection {...{ base, draft, disabled }} publish={publish} />
        </ContentPanel>
      </div>
    </>
  )
}
