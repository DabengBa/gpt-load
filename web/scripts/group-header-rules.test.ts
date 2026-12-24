import assert from 'node:assert/strict'
import test from 'node:test'
import { projectRuntimeConfig } from '../src/shared/control/resources/groups/config-projection.ts'

void test('a group can override only default request headers', () => {
  const defaults = { 'User-Agent': 'sample' }
  assert.deepEqual(projectRuntimeConfig({ header_rules: { default: defaults } }, false), {
    header_rules: { set: {}, default: defaults, remove: [] },
  })
  assert.throws(() => projectRuntimeConfig({ header_rules: { remove: null } }, false))
})
