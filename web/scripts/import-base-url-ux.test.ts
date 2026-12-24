// Import UX contract: the new-group form previews the real model-list request,
// offers a discovered base URL as an explicit draft edit only, and never lets a
// stale discovery response touch the draft.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import test from 'node:test'

function read(relativePath: string): string {
  return readFileSync(fileURLToPath(new URL(relativePath, import.meta.url)), 'utf8')
}

const connectionSection = read(
  '../src/frontends/astryx/features/import/ImportConnectionSection.tsx',
)
const importEditing = read('../src/frontends/astryx/features/import/newGroupImportEditing.ts')
const importState = read('../src/frontends/astryx/features/import/useNewGroupImportState.ts')
const importDiscovery = read('../src/frontends/astryx/features/import/newGroupImportDiscovery.ts')
const suggestionNotice = read('../src/frontends/astryx/features/import/BaseURLSuggestionNotice.tsx')
const existingGroupImport = read('../src/frontends/astryx/features/import/ExistingGroupImport.tsx')

void test('R1: the base URL field previews the actual model-list request URL', () => {
  assert.match(connectionSection, /previewModelListRequestURL/)
  assert.match(connectionSection, /channelId: channel\.channel_id/)
  assert.match(connectionSection, /defaultBaseURL: channel\.default_base_url/)
  assert.match(connectionSection, /import\.connection\.modelListPreview/)
  // The preview belongs to the editable base_url field only.
  assert.match(connectionSection, /const isBaseURL = param\.key === 'base_url'/)
  assert.match(
    connectionSection,
    /\{isBaseURL && \(\s*<(?:p|Text\s+as="p")[^>]*>\s*\{baseURLPreview\(channel, params, t\)\}/,
  )
})

void test('R2: a suggestion is applied only through an explicit control', () => {
  assert.match(suggestionNotice, /classifyBaseURLSuggestion/)
  assert.match(suggestionNotice, /onClick=\{\(\) => onApply\(suggestion\.base_url\)\}/)
  assert.doesNotMatch(suggestionNotice, /useEffect/)
  // A locked draft cannot apply, and the notice says why instead of failing silently.
  assert.match(suggestionNotice, /isDisabled=\{disabled\}/)
  assert.match(suggestionNotice, /import\.connection\.baseURLSuggestionApplyDisabled/)
})

void test('R3: verified and unverified suggestions use different copy', () => {
  assert.match(suggestionNotice, /import\.connection\.baseURLSuggestionVerified/)
  assert.match(suggestionNotice, /import\.connection\.baseURLSuggestionUnverified/)
  assert.match(suggestionNotice, /String\(suggestion\.status_code\)/)
})

void test('R4: the suggestion card disappears once the draft already uses it', () => {
  assert.match(suggestionNotice, /currentBaseURL\.trim\(\) === suggestion\.base_url/)
})

void test('R5: new-group import holds the suggestion and clears it on invalidation', () => {
  assert.match(
    importState,
    /const \[discoveryBaseURLSuggestion, setDiscoveryBaseURLSuggestion\] =\s*useState<ModelDiscoveryBaseURLSuggestion \| null>\(null\)/,
  )
  const invalidate = importEditing.slice(
    importEditing.indexOf('function invalidateDiscovery'),
    importEditing.indexOf('function cancelDefaultChannel'),
  )
  assert.match(invalidate, /setDiscoveryBaseURLSuggestion\(null\)/)
})

void test('R6: a stale discovery response never stores its suggestion', () => {
  const startDiscovery = importEditing.slice(
    importEditing.indexOf('function startDiscovery'),
    importEditing.indexOf('function confirmCandidates'),
  )
  assert.match(
    startDiscovery,
    /isCurrent: \(currentIdentity, currentController\) =>\s*discoveryRefs\.requestIdentity\.current === currentIdentity &&\s*discoveryRefs\.controller\.current === currentController/,
  )
  assert.match(
    startDiscovery,
    /onSuccess: \(result\) => \{[^}]*setDiscoveryBaseURLSuggestion\(result\.base_url_suggestion/,
  )
  const guard = importDiscovery.indexOf('if (!isCurrent(identity, controller)) return')
  const store = importDiscovery.indexOf('onSuccess(result)')
  assert.ok(guard >= 0, 'runDiscovery must guard the response identity')
  assert.ok(store > guard, 'the suggestion must be stored after the identity guard')
})

void test('R7: applying a suggestion writes only the draft base_url', () => {
  const handler = importEditing.slice(
    importEditing.indexOf('function applyBaseURLSuggestion'),
    importEditing.indexOf('function startDiscovery'),
  )
  assert.match(handler, /setChannelParam\('base_url', baseURL\)/)
  assert.doesNotMatch(handler, /discoverGroupModels|updateGroupSettings/)
})

void test('R8: only the new-group flow exposes editable base URL parameters', () => {
  assert.doesNotMatch(existingGroupImport, /ImportConnectionSection|param_fields/)
})
