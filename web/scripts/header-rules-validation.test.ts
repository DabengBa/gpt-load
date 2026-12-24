import assert from 'node:assert/strict'
import test from 'node:test'

import {
  validateHeaderRuleRows,
  type HeaderRuleInput,
} from '../src/shared/domain/settings/header-rules-validation.ts'

// Contract tests for the shared header-rules validator — both the settings
// editors (request + response policies) and the group-settings editor consume
// this, so the error codes are the cross-frontend API surface.

function row(
  rowKey: number,
  action: HeaderRuleInput['action'],
  name: string,
  value = '',
): HeaderRuleInput {
  return { rowKey, action, name, value }
}

function codes(errors: ReturnType<typeof validateHeaderRuleRows>): string[] {
  return errors.map((error) => error.code)
}

void test('valid set/remove rows produce no errors', () => {
  assert.deepEqual(
    validateHeaderRuleRows([row(1, 'set', 'x-custom', 'value'), row(2, 'remove', 'x-legacy')]),
    [],
  )
})

void test('missing and malformed names are reported per row', () => {
  const errors = validateHeaderRuleRows([
    row(1, 'set', '', 'value'),
    row(2, 'set', 'bad name!', 'v'),
    row(3, 'set', 'ok-name', 'v'),
  ])
  assert.deepEqual(errors, [
    { code: 'required', rowKey: 1 },
    { code: 'invalid_name', rowKey: 2 },
  ])
})

void test('duplicate names match case-insensitively and flag both rows', () => {
  const errors = validateHeaderRuleRows([
    row(1, 'set', 'X-Thing', 'a'),
    row(2, 'remove', 'x-thing'),
    row(3, 'set', 'x-other', 'b'),
  ])
  assert.deepEqual(codes(errors), ['duplicate_name', 'duplicate_name'])
  assert.deepEqual(
    errors.map((error) => error.rowKey).sort((a, b) => a - b),
    [1, 2],
  )
})

void test('credential and hop-by-hop names are forbidden for request rules', () => {
  for (const name of ['authorization', 'X-API-Key', 'Cookie', 'connection', 'transfer-encoding']) {
    assert.deepEqual(codes(validateHeaderRuleRows([row(1, 'set', name, 'v')])), [
      'forbidden_set_name',
    ])
  }
  assert.deepEqual(codes(validateHeaderRuleRows([row(1, 'set', 'proxy-whatever', 'v')])), [
    'forbidden_set_name',
  ])
})

void test('the response policy additionally forbids protocol-managed headers', () => {
  const extra = ['content-type', 'set-cookie', 'access-control-allow-origin', 'vary']
  for (const name of extra) {
    assert.deepEqual(
      codes(validateHeaderRuleRows([row(1, 'set', name, 'v')], 'response')),
      ['forbidden_set_name'],
      name,
    )
    // The same names are legal for request rules.
    assert.deepEqual(validateHeaderRuleRows([row(1, 'set', name, 'v')], 'request'), [])
  }
  assert.deepEqual(
    codes(validateHeaderRuleRows([row(1, 'set', 'x-gptload-internal', 'v')], 'response')),
    ['forbidden_set_name'],
  )
})

void test('remove rules skip value validation; set rules reject control bytes', () => {
  assert.deepEqual(validateHeaderRuleRows([row(1, 'remove', 'x-any', '\u0007')]), [])
  assert.deepEqual(codes(validateHeaderRuleRows([row(1, 'set', 'x-any', 'a\u0007b')])), [
    'invalid_value',
  ])
  assert.deepEqual(validateHeaderRuleRows([row(1, 'set', 'x-any', 'a\tb')]), [])
})

void test('request-only default rows validate values and share the duplicate namespace', () => {
  assert.deepEqual(validateHeaderRuleRows([row(1, 'default', 'x-default', 'value')]), [])
  assert.deepEqual(codes(validateHeaderRuleRows([row(1, 'default', 'x-default', 'a\u0007b')])), [
    'invalid_value',
  ])
  assert.deepEqual(
    codes(validateHeaderRuleRows([row(1, 'default', 'x-same', 'v'), row(2, 'set', 'X-Same', 'v')])),
    ['duplicate_name', 'duplicate_name'],
  )
  // Response rules do not expose the default action.
  assert.deepEqual(validateHeaderRuleRows([row(1, 'default', 'x-same', 'v')], 'response'), [])
})
