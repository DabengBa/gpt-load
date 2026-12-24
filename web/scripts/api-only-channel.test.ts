import assert from 'node:assert/strict'
import test from 'node:test'
import { projectChannelList } from '../src/shared/control/resources/channels.ts'

const channel = {
  channel_id: 'cliproxyapi',
  name: 'CLIProxyAPI',
  mark: 'CPA',
  icon: 'cpa',
  search_terms: ['cpa'],
  description: 'External gateway',
  default_base_url: '',
  param_fields: [
    {
      key: 'base_url',
      label: 'Base URL',
      input_kind: 'url',
      required: true,
      sensitive: false,
      default_value: null,
    },
  ],
  credential_fields: [
    {
      key: 'api_key',
      label: 'API key',
      input_kind: 'secret',
      required: true,
      sensitive: true,
      default_value: null,
    },
  ],
  connection: { credential_input: 'batch_text' },
  capabilities: { model_discovery: true, outbound_proxy: true },
  routes: [
    {
      client_protocol: 'openai-completions',
      operation: 'chat_completion',
      route_mode: 'native',
      model_dependent: false,
      possible_modes: [],
    },
  ],
  client_protocols: ['openai-completions'],
}

void test('external CPA and ordinary/cloud channel schemas project without connection kind', () => {
  for (const channel_id of [
    'cliproxyapi',
    'openai',
    'anthropic',
    'gemini',
    'vertex',
    'bedrock',
    'azure',
  ]) {
    const value = { ...channel, channel_id }
    assert.deepEqual(projectChannelList({ items: [value], total: 1 }).items[0], value)
  }
})

void test('a catalog containing Gemini Interactions keeps existing channels selectable', () => {
  const interactions = {
    ...channel,
    channel_id: 'gemini-interactions',
    name: 'Google Gemini Interactions',
    client_protocols: ['gemini-interactions'],
    routes: ['create', 'get', 'cancel', 'delete'].map((action) => ({
      ...channel.routes[0],
      client_protocol: 'gemini-interactions',
      operation: `interactions_${action}`,
    })),
  }
  const catalog = { items: [channel, interactions], total: 2 }
  assert.deepEqual(projectChannelList(catalog), catalog)
})

void test('channel connection rejects any input kind beyond batch text', () => {
  assert.throws(() =>
    projectChannelList({
      items: [{ ...channel, connection: { credential_input: 'authorization' } }],
      total: 1,
    }),
  )
  assert.throws(() =>
    projectChannelList({
      items: [
        {
          ...channel,
          connection: { credential_input: 'batch_text', type: 'api_key' },
        },
      ],
      total: 1,
    }),
  )
})
