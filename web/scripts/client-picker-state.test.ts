import assert from 'node:assert/strict'
import test from 'node:test'

import type { GatewayClientID } from '@shared/domain/home/gateway-clients'

import { createClientPickerModel } from '../src/frontends/astryx/features/home/client-picker-state.ts'

const protocols = [
  'openai-completions',
  'openai-responses',
  'openai-images',
  'openai-embeddings',
  'rerank',
  'anthropic',
  'gemini',
] as const

const clients: Record<GatewayClientID, string> = {
  'cc-switch': 'CC Switch',
  'new-api': 'New API',
  codex: 'Codex',
  'gemini-cli': 'Gemini CLI',
  nextchat: 'NextChat',
  'cherry-studio': 'Cherry Studio',
  'claude-code': 'Claude Code',
  'open-webui': 'Open WebUI',
  cline: 'Cline',
  curl: 'curl',
}

const groups = {
  commandLine: 'Command line',
  desktop: 'Desktop apps',
  web: 'Web and extensions',
  unsupported: 'Not available for this key',
} as const

const labels = { clients, groups }

function ids(items: readonly { id: GatewayClientID }[]): GatewayClientID[] {
  return items.map((item) => item.id)
}

void test('client-picker model filters visible labels and canonical aliases', () => {
  const model = createClientPickerModel({ protocols, labels })
  assert.deepEqual(
    model.sections.map((section) => section.key),
    ['commandLine', 'desktop', 'web'],
  )

  const newAPI = model.items.find((item) => item.id === 'new-api')!
  assert.equal(newAPI.label, 'New API')
  assert.match(newAPI.searchLabel, /new api/i)
  assert.match(newAPI.searchLabel, /new-api/i)
  const localized = createClientPickerModel({
    protocols,
    labels: {
      ...labels,
      clients: { ...clients, 'new-api': '新接口' },
    },
  })
  assert.match(localized.items.find((item) => item.id === 'new-api')!.searchLabel, /新接口/)
  assert.match(newAPI.searchLabel, /oneapi/i)
})

void test('client-picker model groups available clients and flags protocol blockers', () => {
  const model = createClientPickerModel({
    protocols: ['openai-completions'],
    labels,
  })
  assert.deepEqual(
    model.sections.map((section) => section.key),
    ['commandLine', 'desktop', 'web', 'unsupported'],
  )
  assert.deepEqual(ids(model.sections[0]!.options), ['curl'])
  assert.deepEqual(ids(model.sections[1]!.options), ['cc-switch', 'nextchat', 'cherry-studio'])
  assert.deepEqual(ids(model.sections[2]!.options), ['new-api', 'open-webui', 'cline'])
  assert.deepEqual(ids(model.sections[3]!.options), ['codex', 'gemini-cli', 'claude-code'])

  assert.equal(model.items.find((item) => item.id === 'codex')?.description, groups.unsupported)
  assert.equal(model.items.find((item) => item.id === 'cc-switch')?.description, undefined)
})
