import assert from 'node:assert/strict'
import test from 'node:test'
import { projectRuntimeConfig } from '../src/shared/control/resources/groups/config-projection.ts'
import { groupTimeoutKeys } from '../src/shared/domain/groups/settings/group-settings-patch.ts'

void test('stream total override preserves zero and rejects invalid values', () => {
  assert.ok(groupTimeoutKeys.includes('stream_total_timeout'))
  assert.deepEqual(projectRuntimeConfig({ stream_total_timeout: 0 }, false), {
    stream_total_timeout: 0,
  })
  assert.deepEqual(projectRuntimeConfig({}, false), {})
  for (const value of [-1, 1.5, 9_223_372_037]) {
    assert.throws(() => projectRuntimeConfig({ stream_total_timeout: value }, false))
  }
})
