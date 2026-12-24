import assert from 'node:assert/strict'
import test from 'node:test'

import en from '../src/shared/i18n/locales/en-US/monitor.ts'

import zh from '../src/shared/i18n/locales/zh-CN/monitor.ts'

void test('tier-demoted rows only describe schedulability in every locale', () => {
  assert.equal(zh.monitor.schedule.reasons.tier_demoted, '可调度')
  assert.equal(en.monitor.schedule.reasons.tier_demoted, 'Schedulable')
})
