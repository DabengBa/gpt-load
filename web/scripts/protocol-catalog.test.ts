import assert from 'node:assert/strict'
import test from 'node:test'

import {
  enabledDataProtocols,
  knownAccessProtocols,
  protocolCatalog,
} from '../src/shared/control/protocols.ts'
import { requestLogProtocolLabel } from '../src/shared/domain/monitor/log-format.ts'

void test('Gemini Interactions is selectable as a data protocol', () => {
  assert.ok(protocolCatalog.some(({ value }) => value === 'gemini-interactions'))
  assert.ok(knownAccessProtocols.includes('gemini-interactions'))
  assert.ok(enabledDataProtocols.includes('gemini-interactions'))
})

void test('Gemini Interactions does not claim protocol-only routing', () => {
  const entry = protocolCatalog.find(({ value }) => value === 'gemini-interactions')
  assert.ok(entry)
  assert.equal(entry.supportsProtocolOnlyRouting, false)
})

void test('request logs use a readable Gemini Interactions label', () => {
  assert.equal(requestLogProtocolLabel('gemini-interactions'), 'Gemini Interactions')
})
