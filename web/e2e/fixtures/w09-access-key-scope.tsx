import { VStack } from '@astryxdesign/core/VStack'
import { Theme } from '@astryxdesign/core/theme'
import { useState } from 'react'
import { createRoot } from 'react-dom/client'

import {
  AccessKeyScopeEditor,
  type AccessKeyScopeOption,
} from '../../src/frontends/astryx/features/access-keys/AccessKeyScopeEditor'
import { AppI18nProviders } from '../../src/frontends/astryx/app/i18n'
import { createAppI18n } from '../../src/frontends/astryx/app/i18n-store'
import { defaultThemeSlug, themes } from '../../src/astryx-themes'
import type { AccessProtocol } from '../../src/shared/control/types'
import type {
  AccessKeyScopeModes,
  AccessKeyScopeDimension,
  AccessKeyScopeMode,
} from '../../src/shared/domain/access-keys/access-key-scope'
import '../../src/frontends/astryx/entry.css'

const groupOptions: AccessKeyScopeOption[] = [
  { value: 1, label: 'prod', description: 'Production Group', disabled: false },
  { value: 2, label: 'retired', description: 'Legacy Group', disabled: true },
]
const protocolOptions: AccessProtocol[] = ['openai-completions']
const modes: AccessKeyScopeModes = { groups: 'restricted', protocols: 'all', models: 'all' }

function Fixture() {
  const [groups, setGroups] = useState<number[]>([])
  const [, setModes] = useState(modes)
  return (
    <VStack id="w09-scope">
      <AccessKeyScopeEditor
        modes={modes}
        filters={{ groups, protocols: [], models: [], allowed_cidrs: [] }}
        groupOptions={groupOptions}
        groupCatalogState="ready"
        protocolOptions={protocolOptions}
        modelOptions={[]}
        modelInput=""
        disabled={false}
        modelMismatch={false}
        onSetScopeMode={(dimension: AccessKeyScopeDimension, mode: AccessKeyScopeMode) => {
          setModes((current) => ({ ...current, [dimension]: mode }))
        }}
        onGroupsChange={setGroups}
        onProtocolsChange={() => undefined}
        onModelsChange={() => undefined}
        onModelInputChange={() => undefined}
        onAddModel={() => undefined}
      />
      <pre id="w09-groups">{JSON.stringify(groups)}</pre>
    </VStack>
  )
}

void createAppI18n().then(async (i18n) => {
  await i18n.ensureNamespaces(['access-keys'])
  createRoot(document.getElementById('root')!).render(
    <Theme theme={themes[defaultThemeSlug]} mode="light">
      <AppI18nProviders i18n={i18n}>
        <Fixture />
      </AppI18nProviders>
    </Theme>,
  )
})
