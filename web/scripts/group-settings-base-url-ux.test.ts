import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'

function readSource(relativePath: string): string {
  return readFileSync(fileURLToPath(new URL(relativePath, import.meta.url)), 'utf8')
}

const tabSource =
  readSource('../src/frontends/astryx/features/groups/settings/GroupSettingsTab.tsx') +
  readSource(
    '../src/frontends/astryx/features/groups/settings/use-group-settings-editor-actions.ts',
  ) +
  readSource('../src/frontends/astryx/features/groups/settings/use-group-connection-test.ts')
const formSource = [
  '../src/frontends/astryx/features/groups/settings/GroupSettingsBaseForm.tsx',
  '../src/frontends/astryx/features/groups/settings/GroupSettingsBaseFormParts.tsx',
]
  .map(readSource)
  .join('\n')
const enSource = readSource('../src/shared/i18n/locales/en-US/group.ts')
const zhSource = readSource('../src/shared/i18n/locales/zh-CN/group.ts')

void test('R3 draft preview, lightweight test and apply are owned by GroupSettingsTab', () => {
  assert.match(tabSource, /previewModelListRequestURL/)
  assert.match(tabSource, /discoverModels\(apiClient,\s*request,\s*controller\.signal\)/)
  assert.match(tabSource, /credentials_mode:\s*'saved'/)
  assert.match(tabSource, /credentials_mode:\s*'temporary'/)
  assert.match(tabSource, /connection_test:\s*true/)
  assert.match(tabSource, /group_id:\s*groupId/)
  assert.match(formSource, /BaseURLSuggestionNotice/)
  assert.match(tabSource, /updateParam\('base_url',\s*baseURL\)/)
  assert.doesNotMatch(tabSource, /getCredentialDetail/)
  assert.doesNotMatch(tabSource, /revealCredential/)
  assert.doesNotMatch(formSource, /previewModelListRequestURL/)
  assert.doesNotMatch(formSource, /discoverModels/)
  assert.doesNotMatch(formSource, /getCredentialDetail/)
  assert.doesNotMatch(formSource, /revealCredential/)
  assert.doesNotMatch(formSource, /setChannelParam/)
  assert.doesNotMatch(formSource, /discoverModels/)
})

void test('R3 lightweight test reuses safe proxy context and avoids saved secrets', () => {
  assert.match(tabSource, /startBaseURLTest\(temporaryCredentialInput = ''\)/)
  assert.match(tabSource, /const temporaryCredential = temporaryCredentialInput\.trim\(\)/)
  assert.match(tabSource, /credentials_mode:\s*'saved'/)
  assert.match(tabSource, /credentials_mode:\s*'temporary'/)
  assert.match(tabSource, /setTemporaryKeyOpen\(false\)/)
  assert.match(tabSource, /setTestCredential\(''\)/)
  assert.doesNotMatch(tabSource, /scrollIntoView/)
  assert.match(tabSource, /proxyPendingRestore/)
  assert.match(tabSource, /proxyState\.dirty/)
  assert.match(tabSource, /baseURLTestProxy/)
  assert.match(tabSource, /proxy:\s*baseURLTestProxy \?\? null/)
  assert.doesNotMatch(tabSource, /testBaseURLSignature/)
  assert.match(
    tabSource,
    /\.\.\.\(baseURLTestProxy === undefined \? \{\} : \{ proxy: baseURLTestProxy \}\)/,
  )
  assert.doesNotMatch(tabSource, /proxy:\s*draftProxy/)
  assert.match(tabSource, /channel_id:\s*effectiveChannelId/)
  assert.match(tabSource, /params:\s*draft\.params/)
  assert.match(tabSource, /useState<ModelDiscoveryBaseURLSuggestion \| null>/)
  assert.match(tabSource, /useRef<AbortController \| undefined>/)
  assert.match(tabSource, /useRef\(0\)/)
  assert.match(tabSource, /identityRef: baseURLTestIdentityRef/)
  assert.match(tabSource, /identityRef\.current !== identity/)
  assert.match(tabSource, /controller\.signal\.aborted/)
  assert.match(tabSource, /const identity = \+\+baseURLTestIdentityRef\.current/)
})

void test('R3 form renders endpoint preview, migration hint and test action', () => {
  assert.match(formSource, /baseURLPreview/)
  assert.match(formSource, /baseURLVersionWarning/)
  assert.match(formSource, /baseURLMigrationWarning/)
  assert.match(tabSource, /hasUpstreamBaseURLVersionMismatch/)
  assert.match(formSource, /onTestBaseURL/)
  assert.match(formSource, /baseURLTestPending/)
  assert.match(formSource, /baseURLTestResult/)
  assert.match(formSource, /baseURLTestHint/)
  assert.match(formSource, /baseURLTestHint !== undefined/)
  assert.match(formSource, /baseURLSuggestion/)
  assert.match(formSource, /temporaryCredential/)
  assert.match(
    formSource,
    /useCollapsible\(\{\s*isCollapsible: \{ isOpen: props\.temporaryKeyOpen, onOpenChange: props\.onTemporaryKeyOpenChange \}/,
  )
  assert.match(formSource, /\.\.\.disclosure\.triggerProps/)
  assert.match(formSource, /\.\.\.disclosure\.regionProps/)
  assert.match(formSource, /temporaryKeyHelp/)
  assert.match(formSource, /onTestBaseURLWithTemporaryKey/)
  assert.match(formSource, /hideConnectionFields/)
  assert.match(tabSource, /connectionPanelOpen/)
  assert.doesNotMatch(tabSource, /credentialQueryOptions/)
  assert.doesNotMatch(tabSource, /GroupApiKeyEditor/)
})

void test('R3 exposes only group locale keys in both locales', () => {
  for (const source of [enSource, zhSource]) {
    assert.match(source, /baseURLHint:\s*\{/)
    assert.match(source, /proxyEditRequired:\s*'/)
    assert.match(source, /proxyUnavailable:\s*'/)
    assert.match(source, /request:\s*'/)
    assert.match(source, /test:\s*'/)
    assert.match(source, /testing:\s*'/)
    assert.match(source, /error:\s*'/)
    assert.match(source, /migration:\s*'/)
  }
})
