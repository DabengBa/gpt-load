import { Theme } from '@astryxdesign/core/theme'
import { useState } from 'react'
import { createRoot } from 'react-dom/client'

import type { ChannelDto } from '../../src/shared/control/resources/channels'
import { AppI18nProviders } from '../../src/frontends/astryx/app/i18n'
import { createAppI18n } from '../../src/frontends/astryx/app/i18n-store'
import { ChannelPresetPicker } from '../../src/frontends/astryx/components/ChannelPresetPicker'
import { defaultThemeSlug, themes } from '../../src/astryx-themes'
import '../../src/frontends/astryx/entry.css'

function fixtureChannel(
  channel: Partial<ChannelDto> & Pick<ChannelDto, 'channel_id' | 'name'>,
): ChannelDto {
  return {
    mark: 'C',
    icon: '',
    search_terms: [],
    description: '',
    default_base_url: '',
    param_fields: [],
    credential_fields: [],
    connection: { credential_input: 'batch_text' },
    capabilities: { model_discovery: false, outbound_proxy: false },
    routes: [],
    client_protocols: [],
    ...channel,
  }
}

const channels: ChannelDto[] = [
  fixtureChannel({ channel_id: 'openai_compatible', name: 'OpenAI Compatible' }),
  ...Array.from({ length: 12 }, (_, index) =>
    fixtureChannel({ channel_id: `channel-${index}`, name: `Channel ${index}` }),
  ),
  fixtureChannel({ channel_id: 'channel-12', name: 'Sky First' }),
  fixtureChannel({ channel_id: 'channel-13', name: 'Sky Included' }),
  fixtureChannel({ channel_id: 'sky-identifier', name: 'Identifier Alias' }),
  fixtureChannel({
    channel_id: 'channel-15',
    name: 'Term Alias',
    search_terms: ['sky-term'],
  }),
  fixtureChannel({
    channel_id: 'channel-16',
    name: 'Description Alias',
    description: 'sky description',
  }),
]

function Fixture() {
  const [channel, setChannel] = useState<ChannelDto | null>(null)
  return (
    <ChannelPresetPicker
      channels={channels}
      value={channel?.channel_id ?? null}
      selectedChannel={channel}
      loading={false}
      error={false}
      onSelect={setChannel}
      onRetry={() => {}}
    />
  )
}

void createAppI18n().then(async (i18n) => {
  await i18n.ensureNamespaces(['import'])
  createRoot(document.getElementById('root')!).render(
    <Theme theme={themes[defaultThemeSlug]} mode="light">
      <AppI18nProviders i18n={i18n}>
        <Fixture />
      </AppI18nProviders>
    </Theme>,
  )
})
