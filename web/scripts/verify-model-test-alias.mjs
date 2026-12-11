import assert from 'node:assert/strict'
import * as groups from '../src/shared/control/resources/groups.ts'
import * as modelDiff from '../src/shared/domain/groups/models/model-diff.ts'
import { createModelDraft } from '../src/shared/domain/models/model-draft.ts'

const payload = {
  items: [
    {
      id: 'provider-model',
      alias: '',
      alias_enabled: false,
      client_model: 'provider-model',
      test_alias: 'a4g233',
      concurrency_limit: 3,
      entry_id: 'entry-1',
      weight: null,
      priority: null,
      pricing_status: 'configured',
    },
  ],
  total: 1,
  pending: 0,
}

const projected = groups.projectGroupModels(payload)
assert.equal(projected.items[0].test_alias, 'a4g233')

for (const testAlias of [undefined, '', 'A4g233', 'a4g23', 'a4g2333']) {
  const invalid = structuredClone(payload)
  if (testAlias === undefined) delete invalid.items[0].test_alias
  else invalid.items[0].test_alias = testAlias
  assert.throws(
    () => groups.projectGroupModels(invalid),
    `accepted invalid test_alias ${testAlias}`,
  )
}

const secretField = structuredClone(payload)
secretField.items[0].token = 1
assert.throws(() => groups.projectGroupModels(secretField), 'accepted secret-like field')

const draft = createModelDraft(projected.items)
assert.equal(draft[0].test_alias, 'a4g233')
const normalized = modelDiff.normalizedModels(draft)
assert.equal(normalized[0].entry_id, 'entry-1')
assert.equal(normalized[0].concurrency_limit, 3)
assert.equal(Object.hasOwn(normalized[0], 'test_alias'), false)

const changedServerAlias = createModelDraft([{ ...projected.items[0], test_alias: 'b5h244' }])
assert.equal(modelDiff.sameModels(draft, changedServerAlias), true)
console.log('model-test-alias contract: PASS')
