import assert from 'node:assert/strict'
import test from 'node:test'

import enMessages from '../src/shared/i18n/locales/en-US/monitor-logs-after.ts'
import zhMessages from '../src/shared/i18n/locales/zh-CN/monitor-logs-after.ts'

function flatten(value: unknown, prefix = ''): Record<string, string> {
  if (typeof value === 'string') return prefix === '' ? {} : { [prefix]: value }
  if (typeof value !== 'object' || value === null) return {}
  const result: Record<string, string> = {}
  for (const [key, child] of Object.entries(value)) {
    Object.assign(result, flatten(child, prefix === '' ? key : `${prefix}.${key}`))
  }
  return result
}

void test('affinity detail labels resolve without interpolation values in every locale', () => {
  for (const messages of [enMessages, zhMessages]) {
    const flat = flatten(messages)
    for (const key of [
      'affinityOutcomeTitle',
      'affinityFallbackReasonTitle',
      'retryStopReasonTitle',
    ]) {
      const value = flat[key]
      assert.equal(typeof value, 'string', `${key} must be a localized string`)
      assert.equal(value?.includes('{'), false, `${key} must not require interpolation values`)
    }
  }
})
