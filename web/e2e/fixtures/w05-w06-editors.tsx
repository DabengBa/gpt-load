import { Button } from '@astryxdesign/core/Button'
import { VStack } from '@astryxdesign/core/VStack'
import { Theme } from '@astryxdesign/core/theme'
import { StrictMode, useState } from 'react'
import { createRoot } from 'react-dom/client'

import { AppI18nProviders } from '../../src/frontends/astryx/app/i18n'
import { createAppI18n } from '../../src/frontends/astryx/app/i18n-store'
import { HeaderRulesEditor } from '../../src/frontends/astryx/components/HeaderRulesEditor'
import { CredentialTextarea } from '../../src/frontends/astryx/features/import/CredentialTextarea'
import { defaultThemeSlug, themes } from '../../src/astryx-themes'
import type { ChannelDto } from '../../src/shared/control/resources/channels'
import type { HeaderRulesDto } from '../../src/shared/control/types'
import '../../src/frontends/astryx/entry.css'

function channel(
  overrides: Partial<ChannelDto> & Pick<ChannelDto, 'channel_id' | 'name'>,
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
    ...overrides,
  }
}

const singleKeyChannel = channel({
  channel_id: 'fixture_openai',
  name: 'Fixture OpenAI',
  credential_fields: [
    {
      key: 'api_key',
      label: 'API Key',
      input_kind: 'secret',
      required: true,
      sensitive: true,
      default_value: null,
    },
  ],
})

const structuredChannel = channel({
  channel_id: 'fixture_oauth',
  name: 'Fixture OAuth',
  credential_fields: [
    {
      key: 'client_id',
      label: 'Client ID',
      input_kind: 'text',
      required: true,
      sensitive: false,
      default_value: null,
    },
    {
      key: 'client_secret',
      label: 'Client Secret',
      input_kind: 'secret',
      required: true,
      sensitive: true,
      default_value: null,
    },
  ],
})

function Fixture() {
  const structured = new URLSearchParams(window.location.search).has('structured')
  const strict = new URLSearchParams(window.location.search).has('strict')
  const [singleCredential, setSingleCredential] = useState('')
  const [structuredCredential, setStructuredCredential] = useState('')
  const [rules, setRules] = useState<HeaderRulesDto>({ set: {}, default: {}, remove: [] })
  const [valid, setValid] = useState(true)
  const [invalidEdits, setInvalidEdits] = useState(false)

  const fixture = (
    <>
      {structured ? (
        <VStack id="w06-structured">
          <CredentialTextarea
            value={structuredCredential}
            channel={structuredChannel}
            onChange={setStructuredCredential}
          />
        </VStack>
      ) : (
        <VStack id="w06-single">
          <CredentialTextarea
            value={singleCredential}
            channel={singleKeyChannel}
            storageDescription="Paste one API key on a single line."
            onChange={setSingleCredential}
          />
        </VStack>
      )}
      <VStack id="w05">
        <HeaderRulesEditor
          value={rules}
          onChange={setRules}
          onValidChange={setValid}
          onInvalidEditsChange={setInvalidEdits}
        />
      </VStack>
      <pre id="w05-value">{JSON.stringify(rules)}</pre>
      <pre id="w05-valid">{String(valid)}</pre>
      <pre id="w05-invalid-edits">{String(invalidEdits)}</pre>
      <Button
        id="w05-reset"
        label="Reset rules"
        onClick={() => {
          setValid(true)
          setInvalidEdits(false)
          setRules({ set: {}, default: {}, remove: [] })
        }}
      />
    </>
  )
  return strict ? <StrictMode>{fixture}</StrictMode> : fixture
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
