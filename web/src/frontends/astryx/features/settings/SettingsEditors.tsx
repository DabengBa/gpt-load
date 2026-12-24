import { Grid, Stack } from '@astryxdesign/core'
import type { ComponentProps } from 'react'
import { ContentPanel } from '../../components/ContentPanel'
import { BrowserAccessSection } from './BrowserAccessSection'
import { ConnectionSection } from './ConnectionSection'
import { DataMaintenanceSection } from './DataMaintenanceSection'
import { ReliabilitySection } from './ReliabilitySection'
import { RoutingSection } from './RoutingSection'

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
    <Stack gap={4}>
      <ContentPanel>
        <RoutingSection {...{ base, draft, disabled }} publish={publish} />
      </ContentPanel>
      <Grid columns={{ minWidth: 360, max: 2 }} gap={4}>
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
        <ContentPanel>
          <ReliabilitySection {...{ base, draft, disabled }} publish={publish} />
        </ContentPanel>
      </Grid>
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
      <ContentPanel>
        <DataMaintenanceSection {...{ base, draft, disabled }} publish={publish} />
      </ContentPanel>
    </Stack>
  )
}
