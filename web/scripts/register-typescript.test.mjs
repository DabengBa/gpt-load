import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import test from 'node:test'
import { fileURLToPath } from 'node:url'

void test('Node loads TypeScript tests that use transform-only syntax', () => {
  const result = spawnSync(
    process.execPath,
    [
      '--import',
      fileURLToPath(new URL('./register-typescript.mjs', import.meta.url)),
      '--input-type=module',
      '--eval',
      `
        import assert from 'node:assert/strict'
        import { Status, Example } from './typescript-fixture.ts'
        assert.equal(new Example(42).value, 42)
        assert.equal(Status.Ready, 'ready')
      `,
    ],
    { cwd: new URL('.', import.meta.url), encoding: 'utf8' },
  )

  assert.equal(result.status, 0, result.stderr)
})

void test('shared alias loader registers without Node deprecation warnings', () => {
  const result = spawnSync(
    process.execPath,
    [
      '--import',
      fileURLToPath(new URL('./register-shared-alias.mjs', import.meta.url)),
      '--input-type=module',
      '--eval',
      "import('@shared/controllers/import-recovery').then(() => console.log('loaded'))",
    ],
    { cwd: new URL('..', import.meta.url), encoding: 'utf8' },
  )

  assert.equal(result.status, 0, result.stderr)
  assert.match(result.stdout, /loaded/u)
  assert.doesNotMatch(result.stderr, /DEP0205/u)
})
