// The import screen previews the exact upstream GET that model discovery will issue.
// These cases mirror the backend branch table:
//   internal/execution/bifrost/executor.go:807  native passthrough
//   internal/execution/bifrost/executor.go:974  converted list models
//   internal/execution/bifrost/converted.go:525 convertedListModelsTarget
import assert from 'node:assert/strict'
import test from 'node:test'

import { previewModelListRequestURL } from '../src/shared/lib/upstream-base-url.ts'

const cases: Array<{ label: string; channelId: string; baseURL: string; expected: string | null }> =
  [
    {
      label: 'openai appends /v1/models to the SDK default host',
      channelId: 'openai',
      baseURL: 'https://api.openai.com',
      expected: 'https://api.openai.com/v1/models',
    },
    {
      label: 'openai preserves the configured deployment prefix',
      channelId: 'openai',
      baseURL: 'https://api.openai.com/v1',
      expected: 'https://api.openai.com/v1/models',
    },
    {
      label: 'openai removes adjacent duplicate version segments',
      channelId: 'openai',
      baseURL: 'https://api.openai.com/v1/v1/v1',
      expected: 'https://api.openai.com/v1/models',
    },
    {
      label: 'anthropic keeps /v1 from the base prefix',
      channelId: 'anthropic',
      baseURL: 'https://api.anthropic.com',
      expected: 'https://api.anthropic.com/v1/models',
    },
    {
      label: 'gemini base already carries /v1beta',
      channelId: 'gemini',
      baseURL: 'https://generativelanguage.googleapis.com/v1beta',
      expected: 'https://generativelanguage.googleapis.com/v1beta/models',
    },
    {
      label: 'deepseek uses a bare /models suffix',
      channelId: 'deepseek',
      baseURL: 'https://api.deepseek.com',
      expected: 'https://api.deepseek.com/models',
    },
    {
      label: 'openrouter keeps its /api prefix',
      channelId: 'openrouter',
      baseURL: 'https://openrouter.ai/api',
      expected: 'https://openrouter.ai/api/v1/models',
    },
    {
      label: 'groq keeps its /openai prefix',
      channelId: 'groq',
      baseURL: 'https://api.groq.com/openai',
      expected: 'https://api.groq.com/openai/v1/models',
    },
    {
      label: 'xai appends /v1/models',
      channelId: 'xai',
      baseURL: 'https://api.x.ai',
      expected: 'https://api.x.ai/v1/models',
    },
    {
      label: 'openai_compatible appends /models to the configured prefix',
      channelId: 'openai_compatible',
      baseURL: 'https://example.com/custom/v1',
      expected: 'https://example.com/custom/v1/models',
    },
    {
      label: 'fixed-base compatible vendor keeps its version prefix',
      channelId: 'zhipuai',
      baseURL: 'https://open.bigmodel.cn/api/paas/v4',
      expected: 'https://open.bigmodel.cn/api/paas/v4/models',
    },
    {
      label: 'gateway root receives the client protocol path',
      channelId: 'gpt_load',
      baseURL: 'https://gateway.example.com/gateway',
      expected: 'https://gateway.example.com/gateway/v1/models',
    },
    {
      label: 'newapi gateway root receives /v1/models',
      channelId: 'newapi',
      baseURL: 'https://newapi.example.com',
      expected: 'https://newapi.example.com/v1/models',
    },
    {
      label: 'gateway keeps non-v1 version deployment prefixes',
      channelId: 'newapi',
      baseURL: 'https://newapi.example.com/team/v1beta',
      expected: 'https://newapi.example.com/team/v1beta/v1/models',
    },
    {
      label: 'gateway removes only an adjacent duplicate v1',
      channelId: 'newapi',
      baseURL: 'https://newapi.example.com/team/v1/v1',
      expected: 'https://newapi.example.com/team/v1/models',
    },
    {
      label: 'opencode fixed base keeps its own prefix',
      channelId: 'opencode_zen',
      baseURL: 'https://opencode.ai/zen',
      expected: 'https://opencode.ai/zen/v1/models',
    },
    {
      label: 'azure_openai uses a provider-specific endpoint',
      channelId: 'azure_openai',
      baseURL: 'https://example.openai.azure.com',
      expected: null,
    },
    {
      label: 'aws_bedrock uses a provider-specific endpoint',
      channelId: 'aws_bedrock',
      baseURL: 'https://bedrock-runtime.us-east-1.amazonaws.com',
      expected: null,
    },
    {
      label: 'google_vertex uses a provider-specific endpoint',
      channelId: 'google_vertex',
      baseURL: 'https://us-central1-aiplatform.googleapis.com',
      expected: null,
    },
    {
      label: 'unknown channel ids are never guessed',
      channelId: 'not_a_channel',
      baseURL: 'https://example.com',
      expected: null,
    },
  ]

for (const { label, channelId, baseURL, expected } of cases) {
  void test(`preview: ${label}`, () => {
    assert.equal(previewModelListRequestURL({ channelId, baseURL }), expected)
  })
}

void test('preview falls back to the channel default base URL', () => {
  assert.equal(
    previewModelListRequestURL({
      channelId: 'anthropic',
      baseURL: '   ',
      defaultBaseURL: 'https://api.anthropic.com',
    }),
    'https://api.anthropic.com/v1/models',
  )
})

void test('preview prefers the typed base URL over the channel default', () => {
  assert.equal(
    previewModelListRequestURL({
      channelId: 'openai_compatible',
      baseURL: 'https://proxy.example.com/v1',
      defaultBaseURL: 'https://api.example.com/v1',
    }),
    'https://proxy.example.com/v1/models',
  )
})

void test('preview normalizes trailing slashes and surrounding whitespace', () => {
  assert.equal(
    previewModelListRequestURL({
      channelId: 'openai_compatible',
      baseURL: ' https://example.com/v1/ ',
    }),
    'https://example.com/v1/models',
  )
})

void test('preview returns null without any base URL', () => {
  assert.equal(previewModelListRequestURL({ channelId: 'gpt_load', baseURL: '' }), null)
  assert.equal(previewModelListRequestURL({ channelId: 'gpt_load' }), null)
})

void test('preview returns null for an invalid base URL', () => {
  assert.equal(
    previewModelListRequestURL({ channelId: 'openai_compatible', baseURL: 'ftp://example.com' }),
    null,
  )
  assert.equal(previewModelListRequestURL({ channelId: 'openai', baseURL: 'not a url' }), null)
})
