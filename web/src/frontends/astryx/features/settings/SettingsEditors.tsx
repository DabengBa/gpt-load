import { Text } from '@astryxdesign/core'
import type { ComponentProps } from 'react'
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

  setHeaderRulesRawValid: BrowserProps['onHeaderRulesRawValidChange']
  setResponseRulesValid: BrowserProps['onResponseRulesValidChange']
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

  setHeaderRulesRawValid,
  setResponseRulesValid,
  setHeaderRulesInvalidEdits,
  setResponseRulesInvalidEdits,
}: SettingsEditorsProps) {
  return (
    <>
      <Text as="div" type="inherit" display="block" xstyle={styles.fullWidth}>
        <ContentPanel>
          <RoutingSection {...{ base, draft, disabled }} publish={publish} />
        </ContentPanel>
      </Text>
      <Text as="div" type="inherit" display="block" xstyle={styles.contentSection}>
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
      </Text>
      <Text as="div" type="inherit" display="block" xstyle={styles.contentSection}>
        <ContentPanel>
          <ReliabilitySection {...{ base, draft, disabled }} publish={publish} />
        </ContentPanel>
      </Text>
      <Text as="div" type="inherit" display="block" xstyle={[styles.contentSection, styles.fullWidth]}>
        <ContentPanel>
          <BrowserAccessSection
            {...{ base, draft, disabled }}
            publish={publish}
            resetKey={browserAccessEditorRevision}

            onHeaderRulesRawValidChange={setHeaderRulesRawValid}
            onResponseRulesValidChange={setResponseRulesValid}
            onHeaderRulesInvalidEditsChange={setHeaderRulesInvalidEdits}
            onResponseRulesInvalidEditsChange={setResponseRulesInvalidEdits}
          />
        </ContentPanel>
      </Text>
      <Text as="div" type="inherit" display="block" xstyle={[styles.contentSection, styles.fullWidth]}>
        <ContentPanel>
          <DataMaintenanceSection {...{ base, draft, disabled }} publish={publish} />
        </ContentPanel>
      </Text>
    </>
  )
}
