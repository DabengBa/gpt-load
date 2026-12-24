// Existing-group import (read-only): the operator can verify the Group's
// configured address with the key they are about to import, but nothing is
// written — the discovered candidate is only shown with a Settings link.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import test from 'node:test'

function read(relativePath: string): string {
  return readFileSync(fileURLToPath(new URL(relativePath, import.meta.url)), 'utf8')
}

const root = '../src/frontends/astryx/features/import/'
const actions = read(root + 'parts/useExistingGroupImportActions.ts')
const runTest = read(root + 'parts/existingGroupImportBaseURLTest.ts')
const existingGroupImport = [
  read(root + 'ExistingGroupImport.tsx'),
  actions,
  runTest,
  read(root + 'parts/useExistingGroupImportState.ts'),
  read(root + 'parts/existingGroupImportContent.tsx'),
  read(root + 'parts/existingGroupImportViews.tsx'),
  read(root + 'parts/useBaseURLTestSync.ts'),
].join('\n')

function between(source: string, start: string, end: string): string {
  const from = source.indexOf(start)
  const to = source.indexOf(end)
  assert.ok(from >= 0, `missing ${start}`)
  assert.ok(to > from, `missing ${end} after ${start}`)
  return source.slice(from, to)
}

void test('R1: the read-only test sends the Group address with the entered key', () => {
  const start = between(actions, 'function startBaseURLTest', 'async function selectGroup')
  assert.match(start, /group_id: selectedGroup\.id/)
  assert.match(start, /credentials: credential/)
  assert.match(runTest, /discoverModels\(apiClient, request, controller\.signal\)/)
})

void test('R2: the test is never sent for an occupied Group or without a single key', () => {
  const start = between(actions, 'function startBaseURLTest', 'async function selectGroup')
  assert.match(start, /!baseURLTestable \|\|/)
  assert.match(existingGroupImport, /credential_configured === false/)
  assert.match(start, /credential === null/)
})

void test('R3: a stale response cannot publish its candidate', () => {
  assert.match(actions, /baseURLTestIdentityRef\.current === currentIdentity/)
  assert.match(actions, /baseURLTestControllerRef\.current === currentController/)
  const guard = runTest.indexOf('if (!controls.isCurrent(identity, controller)) return')
  const store = runTest.indexOf('controls.setSuggestion(')
  assert.ok(guard >= 0, 'runBaseURLTest must guard the response identity')
  assert.ok(store > guard, 'the candidate must be stored after the identity guard')
})

void test('R4: the flow stays read-only — no apply, no group mutation', () => {
  assert.doesNotMatch(existingGroupImport, /BaseURLSuggestionNotice/)
  assert.doesNotMatch(existingGroupImport, /onApplyBaseURLSuggestion/)
  assert.doesNotMatch(existingGroupImport, /updateGroupSettings/)
})

void test('R5: the candidate links to Group Settings instead of being applied here', () => {
  assert.match(existingGroupImport, /import\.connection\.baseURLSuggestionSettings/)
  assert.match(existingGroupImport, /tab=settings/)
  assert.match(existingGroupImport, /String\(model\.baseURLSuggestion\.status_code\)/)
})

void test('R6: the credential submit path is untouched', () => {
  const submit = between(actions, 'async function submit', 'async function abandonOperation')
  assert.match(submit, /beginImportCredentials/)
  assert.doesNotMatch(submit, /discoverModels|baseURLTest/)
  assert.match(existingGroupImport, /import\.existing\.submit/)
})

void test('R7: verification state clears when the target or key changes', () => {
  assert.match(
    existingGroupImport,
    /baseURLTestSignature = JSON\.stringify\(\[\s*selectedGroup\?\.id/,
  )
  assert.match(existingGroupImport, /setBaseURLTestState\([\s\S]*?suggestion: null/)
  assert.match(existingGroupImport, /onInvalidate: invalidateBaseURLTest/)
  assert.match(existingGroupImport, /onInvalidate\(\)/)
})
