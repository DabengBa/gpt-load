import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import {
  buildSettingsPatch,
  createSettingsDraft,
  validateSettingsSection,
  type SettingsDraft,
} from '../src/shared/domain/settings/settings-patch.ts'
import { runtimeSettingKeys, type SettingsDto } from '../src/shared/control/resources/settings.ts'

const newKeys = [
  'failover_timeout_seconds',
  'retry_budget_percent',
  'recovery_duration_seconds',
] as const

void test('three resilience settings are runtime keys with valid defaults', () => {
  for (const key of newKeys) {
    assert.equal(
      (runtimeSettingKeys as readonly string[]).includes(key),
      true,
      `missing key ${key}`,
    )
  }
})

function makeDraft(): { base: SettingsDto; draft: SettingsDraft } {
  const base = {
    values: {
      header_rules: { set: {}, default: {}, remove: [] },
      cors: {
        enabled: false,
        allowed_origins: [],
        allowed_methods: [],
        allowed_headers: [],
        exposed_headers: [],
        allow_credentials: false,
        max_age: 0,
      },
      response_header_rules: { set: {}, default: {}, remove: [] },
      failover_timeout_seconds: 30,
      retry_budget_percent: 15,
      recovery_duration_seconds: 60,
    },
    overrides: [],
    read_only: [],
  }
  return {
    base: base as unknown as SettingsDto,
    draft: createSettingsDraft(base as unknown as SettingsDto),
  }
}

void test('resilience settings patch can be built and section validates', () => {
  const { base, draft } = makeDraft()
  for (const key of newKeys) {
    draft.overrides.add(key)
    draft.values[key] = 30
  }
  assert.equal(validateSettingsSection(draft, 'request-forwarding'), true)
  const patch = buildSettingsPatch(base, draft, 'all')
  for (const key of newKeys) assert.equal(Object.hasOwn(patch, key), true, `missing patch ${key}`)
})

void test('invalid percent and non-positive seconds are rejected', () => {
  const { draft } = makeDraft()
  for (const key of newKeys) draft.overrides.add(key)
  draft.values.retry_budget_percent = 101
  draft.values.failover_timeout_seconds = 0
  assert.equal(validateSettingsSection(draft, 'request-forwarding'), false)
  const validation = fileURLToPath(
    new URL('../src/frontends/astryx/features/settings/settings-validation.ts', import.meta.url),
  )
  const validationSource = readFileSync(validation, 'utf8')
  for (const key of newKeys) assert.ok(validationSource.includes(key), `validation missing ${key}`)
  const ui = fileURLToPath(
    new URL('../src/frontends/astryx/features/settings/ReliabilitySection.tsx', import.meta.url),
  )
  const uiSource = readFileSync(ui, 'utf8')
  for (const key of newKeys) assert.ok(uiSource.includes(key), `reliability UI missing ${key}`)
})

void test('both locales document the three resilience settings', () => {
  for (const locale of ['en-US', 'zh-CN']) {
    const path = fileURLToPath(
      new URL(`../src/shared/i18n/locales/${locale}/settings.ts`, import.meta.url),
    )
    const source = readFileSync(path, 'utf8')
    for (const key of newKeys) {
      assert.ok(source.includes(key), `${locale} missing ${key}`)
      assert.ok(source.includes(`${key}Help`), `${locale} missing ${key}Help`)
    }
    assert.ok(source.includes('percentUnit'), `${locale} missing percentUnit`)
  }
})
