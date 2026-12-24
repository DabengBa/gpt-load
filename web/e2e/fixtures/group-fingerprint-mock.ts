import type { Page, Route } from '@playwright/test'

const RUNTIME = {
  first_byte_timeout: 30,
  request_timeout: 60,
  stream_idle_timeout: 30,
  stream_total_timeout: 600,
  blacklist_threshold: 3,
  header_rules: { set: {}, remove: [] },
  affinity_enabled: false,
  responses_websocket_enabled: false,
  responses_reasoning_status_filter_enabled: false,
  parameter_overrides: [],
}

const SITE_ACCESS = {
  user_id: '',
  token_configured: false,
  site_root_url: '',
  snapshot: null,
}

export const fingerprintLogID = '9f1c2b3a-4d5e-4f60-8a9b-0c1d2e3f4a5b'

const MODEL_ROW = {
  id: 'gpt-5.4',
  concurrency_limit: 3,
  alias: '',
  alias_enabled: false,
  client_model: 'gpt-5.4',
  test_alias: 'a4g233',
  entry_id: 'entry-1',
  weight: null,
  priority: null,
  pricing_status: 'configured',
}

export interface FingerprintChallengeFixture {
  id: string
  expected_count: number
  outcome: string
  reason: string | null
  log_id: string | null
  latency_ms: number
  status_code: number | null
  retryable?: boolean
}

export interface FingerprintSuccessFixture {
  run_id?: string
  group_id: number
  group_name: string
  model: string
  challenges: FingerprintChallengeFixture[]
  analysis: {
    decision: string
    prediction: string
    prediction_name: string
    probability: number
    family_prediction: string
    family_prediction_name: string
    ranking_score: number
    probability_status: string
    probability_scope: string
    calibration: { method: string; run: string; tau: number; sha256: string | null }
    used_outputs: number
    method: string
    results: Array<{
      model: string
      display_name: string
      family: string
      family_name: string
      score: number
      probability: number
    }>
    diagnostics: Array<{
      index: number
      accepted: boolean
      parsed_numbers: number
      minimum_numbers: number
      raw_out_of_range_count: number
    }>
    sequence: { autocorrelation: number; small_step_share: number; model_like: boolean }
    model_version: { base_sha256: string }
    evidence: {
      insufficient: boolean
      label: string
      reason: string
      threshold: number | null
      method: string
    }
  }
  failure: string | null
  context_check: {
    status: string
    expected_input_tokens: number
    reported_input_tokens: number | null
    delta: number | null
    log_id: string | null
  }
  tested_at_ms: number
}

// Mirrors control.ModelTraceProbeResponse with the analysis/failure either-or.
export function fingerprintSuccess(): FingerprintSuccessFixture {
  return {
    group_id: 1,
    group_name: 'Fingerprint Group',
    model: 'gpt-5.4',

    challenges: [
      {
        id: 'query-01',
        expected_count: 218,
        outcome: 'succeeded',
        reason: null,
        log_id: fingerprintLogID,
        latency_ms: 1_240,
        status_code: 200,
      },
      {
        id: 'query-02',
        expected_count: 233,
        outcome: 'succeeded',
        reason: null,
        log_id: fingerprintLogID,
        latency_ms: 1_310,
        status_code: 200,
      },
      {
        id: 'query-03',
        expected_count: 300,
        outcome: 'succeeded',
        reason: null,
        log_id: fingerprintLogID,
        latency_ms: 1320,
        status_code: 200,
      },
    ],
    analysis: {
      decision: 'scored',
      prediction: 'gpt-5.4',
      prediction_name: 'GPT-5.4',
      probability: 0.912,
      family_prediction: 'gpt',
      family_prediction_name: 'GPT',
      ranking_score: 2.2,
      probability_status: 'reference_calibrated',
      probability_scope: 'reference-closed-set',
      calibration: { method: 'ranking-temperature', run: 'test', tau: 4.8, sha256: null },
      used_outputs: 3,
      method: 'shared-detector-v2',
      results: [
        {
          model: 'gpt-5.4',
          display_name: 'GPT-5.4',
          family: 'gpt',
          family_name: 'GPT',
          score: 2.2,
          probability: 0.912,
        },
        {
          model: 'gpt-5.6-sol',
          display_name: 'GPT-5.6',
          family: 'gpt',
          family_name: 'GPT',
          score: 1,
          probability: 0.081,
        },
      ],
      diagnostics: [
        {
          index: 0,
          accepted: true,
          parsed_numbers: 218,
          minimum_numbers: 200,
          raw_out_of_range_count: 0,
        },
      ],
      sequence: { autocorrelation: 0, small_step_share: 0, model_like: true },
      model_version: { base_sha256: 'test' },
      evidence: {
        insufficient: true,
        label: 'Calibrated ranking',
        reason: 'Closed set',
        threshold: null,
        method: 'reference-calibrated-ranking',
      },
    },
    failure: null,
    context_check: {
      status: 'no_anomaly',
      expected_input_tokens: 6,
      reported_input_tokens: 10,
      delta: 4,
      log_id: fingerprintLogID,
    },
    tested_at_ms: 1_792_714_550_837,
  }
}

export interface FingerprintMock {
  calls: unknown[]
  retryCalls: unknown[]
  run: (result: unknown) => void
  failNext: (code: string) => void
  retry: (result: unknown, options?: { fail?: boolean; wait?: Promise<void> }) => void
}

export async function mockGroupFingerprint(page: Page): Promise<FingerprintMock> {
  const calls: unknown[] = []
  const retryCalls: unknown[] = []
  const failures: string[] = []
  let probeResult: unknown = fingerprintSuccess()
  let retryResult: { result: unknown; fail: boolean; wait?: Promise<void> } | null = null
  await page.addInitScript((key) => {
    window.localStorage.setItem('gpt-load.auth-key', key)
    window.localStorage.setItem('gpt-load.locale', 'en-US')
  }, 'e2e-auth-key')
  await page.route('**/api/**', async (route: Route) => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    const fulfill = (data: unknown, status = 200, code: number | string = 0, message = 'ok') =>
      route.fulfill({
        status,
        contentType: 'application/json',
        body: JSON.stringify(status === 200 ? { code, message, data } : { code, message }),
      })
    if (path === '/api/auth/session')
      return fulfill({ authenticated: true, principal_type: 'admin' })
    if (path === '/api/channels')
      return fulfill({
        items: [
          {
            channel_id: 'openai',
            name: 'OpenAI',
            mark: 'OA',
            icon: 'openai',
            search_terms: ['openai'],
            description: '',
            default_base_url: 'https://api.openai.com',
            param_fields: [],
            credential_fields: [],
            connection: { credential_input: 'batch_text' },
            capabilities: { model_discovery: false, outbound_proxy: false },
            routes: [
              {
                client_protocol: 'openai-completions',
                operation: 'chat_completion',
                route_mode: 'native',
                model_dependent: false,
                possible_modes: [],
              },
              {
                client_protocol: 'openai-completions',
                operation: 'probe',
                route_mode: 'native',
                model_dependent: false,
                possible_modes: [],
              },
            ],
            client_protocols: ['openai-completions'],
          },
        ],
        total: 1,
      })
    const groupBase = {
      id: 1,
      name: 'Fingerprint Group',
      channel_id: 'openai',
      params: {},
      provider_url: null,
    }
    if (path === '/api/groups/1')
      return fulfill({
        ...groupBase,
        service_status: 'available',
        service_status_reason: null,
        credential_configured: true,
        credential_status: 'available',
        model_count: 1,
      })
    if (path === '/api/groups/1/settings')
      return fulfill({
        name: groupBase.name,
        channel_id: groupBase.channel_id,
        params: groupBase.params,
        provider_url: groupBase.provider_url,
        enabled: true,
        site_access: SITE_ACCESS,
        overrides: RUNTIME,
        effective: {
          first_byte_timeout: RUNTIME.first_byte_timeout,
          request_timeout: RUNTIME.request_timeout,
          stream_idle_timeout: RUNTIME.stream_idle_timeout,
          stream_total_timeout: 600,
          blacklist_threshold: RUNTIME.blacklist_threshold,
          header_rules: RUNTIME.header_rules,
          affinity_enabled: RUNTIME.affinity_enabled,
          responses_websocket_enabled: RUNTIME.responses_websocket_enabled,
          responses_reasoning_status_filter_enabled:
            RUNTIME.responses_reasoning_status_filter_enabled,
        },
        proxy: {
          configured_mode: 'inherit',
          effective_mode: 'direct',
          effective_source: 'default',
          has_auth: false,
        },
      })
    if (path === '/api/groups/1/models')
      return fulfill({ items: [MODEL_ROW], total: 1, pending: 0 })
    if (path === '/api/groups/1/credential') return fulfill({ credential: null })
    if (path === '/api/modeltrace-probe') {
      calls.push(request.postDataJSON())
      const failure = failures.shift()
      if (failure !== undefined) {
        return fulfill(
          undefined,
          503,
          failure,
          'ModelTrace fingerprint detection is not configured',
        )
      }
      return fulfill(structuredClone(probeResult))
    }
    if (path === '/api/modeltrace-probe/retry') {
      retryCalls.push(request.postDataJSON())
      const queued = retryResult
      retryResult = null
      if (queued?.wait) await queued.wait
      if (!queued || queued.fail)
        return fulfill(undefined, 503, 'MODELTRACE_UNAVAILABLE', 'retry unavailable')
      return fulfill(queued.result)
    }
    if (path === '/api/logs') return fulfill({ items: [], next_cursor: null })
    return fulfill({})
  })
  return {
    calls,
    retryCalls,
    run: (result: unknown) => {
      probeResult = result
    },
    failNext: (code: string) => failures.push(code),
    retry: (result: unknown, options = {}) => {
      retryResult = { result, fail: options.fail === true, wait: options.wait }
    },
  }
}
