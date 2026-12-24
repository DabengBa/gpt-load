import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const source = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), 'utf8')

void test('system stream total timeout uses its own non-negative range message', () => {
  const connection = source('frontends/astryx/features/settings/ConnectionSection.tsx')
  assert.match(
    connection,
    /key === 'stream_total_timeout'\s*\? t\('settings\.runtime\.streamTotalTimeoutError'\)/,
  )
  for (const locale of ['en-US', 'zh-CN']) {
    const settings = source(`shared/i18n/locales/${locale}/settings.ts`)
    assert.match(settings, /streamTotalTimeoutError: '[^']*0[^']*9,223,372,036/)
  }
})

void test('group stream total timeout shows its range beside an invalid input', () => {
  const advanced = source('frontends/astryx/features/groups/settings/GroupSettingsAdvanced.tsx')
  assert.match(advanced, /group\.settings\.runtime\.streamTotalTimeoutError/)
  assert.match(advanced, /status=\{[\s\S]*?streamTotalTimeoutError/)
  for (const locale of ['en-US', 'zh-CN']) {
    const group = source(`shared/i18n/locales/${locale}/group.ts`)
    assert.match(group, /streamTotalTimeoutError: '[^']*0[^']*9,223,372,036/)
  }
})
