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
const settings =
  readSource('features/groups/settings/GroupSettingsTab.tsx') +
  readSource('features/groups/settings/use-group-connection-test.ts')

test('credential replacement lives only in the central API keys card', () => {
  assert.match(card, /import\s*\{[^}]*GroupApiKeyEditor/s)
  assert.match(card, /<GroupApiKeyEditor\s+groupId=\{groupId\}\s+credential=\{item\}/s)
  assert.doesNotMatch(card, /GroupCredentialRecord[^<]*<[^/]*GroupCredentialRecord/s)
  assert.doesNotMatch(settings, /GroupApiKeyEditor/)
  assert.doesNotMatch(settings, /connectionPanelCredential/)
  assert.doesNotMatch(settings, /credentialQueryOptions/)
  assert.doesNotMatch(settings, /connectionCredential:/)
  assert.match(settings, /credentials_mode:\s*'saved'/)
  assert.match(settings, /credentials_mode:\s*'temporary'/)
})

test('the credential editor has no Copy key or reveal flow', () => {
  assert.doesNotMatch(editor, /CopyChip/)
  assert.doesNotMatch(editor, /revealCredential/)
  assert.doesNotMatch(editor, /copyControllersRef/)
  assert.doesNotMatch(editor, /resolveCopyValue/)
  assert.doesNotMatch(editor, /t\('group\.credentials\.copy'\)/)
  assert.match(editor, /t\('group\.credentials\.update\.action'\)/)
  assert.match(editor, /updateCredential\(/)
})
