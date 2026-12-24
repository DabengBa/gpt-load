import assert from 'node:assert/strict'
import test from 'node:test'

import { parseCssDurationMs } from '../src/frontends/astryx/theme/use-motion-list.ts'

void test('parseCssDurationMs parses ms and s values and rejects invalid inputs', () => {
  assert.equal(parseCssDurationMs('105ms'), 105)
  assert.equal(parseCssDurationMs(' 255ms '), 255)
  assert.equal(parseCssDurationMs('0ms'), 0)
  assert.equal(parseCssDurationMs('0.15s'), 150)
  assert.equal(parseCssDurationMs('1.5s'), 1500)
  assert.equal(parseCssDurationMs(''), null)
  assert.equal(parseCssDurationMs('   '), null)
  assert.equal(parseCssDurationMs('-10ms'), null)
  assert.equal(parseCssDurationMs('NaNms'), null)
  assert.equal(parseCssDurationMs('12px'), null)
})
