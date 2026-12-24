import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'

function readSource(relativePath: string): string {
  return readFileSync(
    fileURLToPath(new URL(`../src/frontends/astryx/${relativePath}`, import.meta.url)),
    'utf8',
  )
}

const editor = readSource('features/groups/credentials/GroupApiKeyEditor.tsx')
const card = readSource('features/groups/credentials/GroupCredentialsTab.tsx')
const record = readSource('features/groups/credentials/GroupCredentialRecord.tsx')
const settings =
  readSource('features/groups/settings/GroupSettingsTab.tsx') +
  readSource('features/groups/settings/use-group-connection-test.ts')

void test('credential replacement lives only in the central API keys card', () => {
  assert.match(card, /import\s*\{[^}]*GroupApiKeyEditor/s)
  assert.match(card, /<GroupApiKeyEditor\b/)
  assert.doesNotMatch(settings, /GroupApiKeyEditor/)
  assert.doesNotMatch(settings, /connectionPanelCredential/)
  assert.doesNotMatch(settings, /credentialQueryOptions/)
  assert.doesNotMatch(settings, /connectionCredential:/)
  assert.match(settings, /credentials_mode:\s*'saved'/)
  assert.match(settings, /credentials_mode:\s*'temporary'/)
})

void test('the credential editor has no Copy key or reveal flow', () => {
  const credentialSurface = editor + card + record
  assert.doesNotMatch(credentialSurface, /revealCredential|group\.credentials\.copy['"]/)
  assert.match(record, /<CopyButton\s+value=\{detail\}/)
  assert.match(editor, /updateCredential\(/)
})
