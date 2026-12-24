import assert from 'node:assert/strict'
import test from 'node:test'
import {
  projectAccessKeyMetadata,
  projectAccessKeyCostLimitRuleStatus,
} from '@shared/control/resources/access-keys/projection'
import {
  buildAccessKeyUpdatePatch,
  createAccessKeyDraft,
} from '@shared/domain/access-keys/access-key-patch'

void test('concurrency edit is saved and quota amounts are projected', () => {
  const rule = projectAccessKeyCostLimitRuleStatus({
    id: 1,
    kind: 'total',
    limit_usd: '1',
    used_usd: '0.1',
    reserved_usd: '0.2',
    remaining_usd: '0.7',
    status: 'available',
  })
  assert.deepEqual([rule.used_usd, rule.reserved_usd, rule.remaining_usd], ['0.1', '0.2', '0.7'])
  const key = projectAccessKeyMetadata({
    id: 1,
    name: 'key',
    masked_key: 'sk-****0000',
    status: 'active',
    filters: { groups: [], protocols: [], models: [], allowed_cidrs: [] },
    expires_at_ms: null,
    rpm_limit: 0,
    concurrency_limit: 2,
    cost_limit_rules: [],
    created_at_ms: 1,
    updated_at_ms: 1,
  })
  const draft = createAccessKeyDraft(key)
  draft.concurrency_limit = 8
  assert.deepEqual(buildAccessKeyUpdatePatch(key, draft), { concurrency_limit: 8 })
})
