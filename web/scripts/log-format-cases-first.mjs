import {
  attempt,
  item,
  detail,
  retryAttempt,
  terminalAttempt,
  reason,
  reasonCase,
  sequenceCase,
  reasonCodeCase,
  successfulRequest,
  successfulFinalAttempt,
  rateLimitThen,
} from './log-format-fixtures.mjs'

export const cases = [
  {
    name: 'list timing excludes the failed provider wait',
    run: (m) =>
      m.formatLogProviderTiming(
        item({
          stream: true,
          first_response_ms: 13000,
          duration_ms: 18000,
          provider_first_response_ms: 3000,
          final_attempt_duration_ms: 8000,
        }),
      ),
    expect: '3.0s / 8.0s',
  },
  {
    name: 'list timing without attempts does not substitute request duration',
    run: (m) =>
      m.formatLogProviderTiming(
        item({ stream: true, duration_ms: 18000, final_attempt_duration_ms: null }),
      ),
    expect: '—',
  },
  {
    name: 'output rate uses final provider measurement, not the whole retry chain',
    run: (m) =>
      m.formatLogOutputRate(
        item({
          stream: true,
          first_response_ms: 13000,
          duration_ms: 18000,
          output_tokens: '100',
          provider_tokens_per_second: 25,
        }),
        'en-US',
      ),
    expect: '25 t/s',
  },
  {
    name: 'missing provider output rate stays unavailable',
    run: (m) =>
      m.formatLogOutputRate(
        item({ stream: true, first_response_ms: 13000, duration_ms: 18000, output_tokens: '100' }),
        'en-US',
      ),
    expect: '—',
  },
  ...[
    [0, '0.0s'],
    [1, '0.0s'],
    [500, '0.5s'],
    [999, '1.0s'],
    [1000, '1.0s'],
    [6360, '6.4s'],
    [17500, '17.5s'],
    [60000, '60.0s'],
    [3600123, '3600.1s'],
    [-1, '—'],
    [NaN, '—'],
  ].map(([milliseconds, expected]) => ({
    name: `duration ${milliseconds} uses seconds`,
    run: (m) => m.formatLogDuration(milliseconds),
    expect: expected,
  })),
  reasonCase(
    'terminal attempt wins over an earlier retried summary',
    rateLimitThen(terminalAttempt(2, 'upstream_host_error', 'upstream exploded')),
    reason(2, 'upstream_host_error', 'upstream exploded', 'terminal_attempt'),
  ),
  {
    name: 'terminal attempt identity is the last terminate action',
    run: (m) => {
      const log = detail({}, [
        attempt({ sequence: 1, action: 'terminate' }),
        attempt({ sequence: 2, action: 'retry', will_retry: true }),
        attempt({ sequence: 3, action: 'terminate' }),
      ])
      return m.terminalRequestLogAttempt(log.attempts)?.sequence ?? null
    },
    expect: 3,
  },
  reasonCase(
    'no terminating attempt falls back to the last attempt with a reason',
    rateLimitThen(
      attempt({
        sequence: 2,
        action: 'retry',
        will_retry: false,
        error_code: '',
        error_summary: '',
      }),
    ),
    reason(1, 'rate_limit_exceeded', 'was rate limited', 'summary_attempt'),
  ),
  reasonCase(
    'terminal attempt without a reason falls back to the last summary attempt',
    rateLimitThen(terminalAttempt(2, '', '')),
    reason(1, 'rate_limit_exceeded', 'was rate limited', 'summary_attempt'),
  ),
  reasonCase(
    'request level reason is the fallback when there are no attempts',
    detail({ error_code: 'no_available_candidate', error_summary: 'was rate limited' }),
    reason(null, 'no_available_candidate', 'was rate limited', 'request'),
  ),
  reasonCase(
    'request level reason is the fallback for the list projection without attempts',
    item({ error_code: 'invalid_key', error_summary: 'supplier rejected the key' }),
    reason(null, 'invalid_key', 'supplier rejected the key', 'request'),
  ),
  {
    name: 'success never reports a key reason from a retried failure',
    run: (m) => {
      const log = successfulRequest([
        attempt({
          sequence: 1,
          action: 'retry',
          will_retry: true,
          error_summary: 'was rate limited',
        }),
        successfulFinalAttempt(),
      ])
      return m.requestLogKeyReason(log)
    },
    expect: null,
  },
  {
    name: 'success still surfaces an explicit request level summary',
    run: (m) => {
      const log = detail({
        status: 'success',
        status_code: 200,
        error_code: 'partial',
        error_summary: 'usage incomplete',
      })
      return m.requestLogKeyReason(log)
    },
    expect: reason(null, 'partial', 'usage incomplete', 'request'),
  },
  {
    name: 'empty reasons are never a key reason',
    run: (m) => {
      const log = detail({ error_code: '  ', error_summary: '\n' }, [
        attempt({ error_code: '', error_summary: '   ' }),
      ])
      return m.requestLogKeyReason(log)
    },
    expect: null,
  },
  {
    name: 'reason identity prefers the normalized summary',
    run: (m) =>
      m.requestLogReasonIdentity({
        error_code: 'rate_limit_exceeded',
        error_summary: '  was\nrate limited ',
      }),
    expect: 'was rate limited',
  },
  {
    name: 'reason identity falls back to the normalized error code',
    run: (m) =>
      m.requestLogReasonIdentity({ error_code: ' upstream_host_error ', error_summary: '  ' }),
    expect: 'upstream_host_error',
  },
  {
    name: 'hasRequestLogReason rejects whitespace only reasons',
    run: (m) => [
      m.hasRequestLogReason({ error_code: 'x', error_summary: '' }),
      m.hasRequestLogReason({ error_code: ' ', error_summary: '\t' }),
    ],
    expect: [true, false],
  },
  reasonCodeCase(
    'key reason code is hidden when the summary already shows the same text',
    reason(1, 'rate_limit_exceeded', 'rate_limit_exceeded', 'terminal_attempt'),
    '',
  ),
  reasonCodeCase(
    'key reason code is shown when it adds information',
    reason(1, 'rate_limit_exceeded', 'was rate limited', 'terminal_attempt'),
    'rate_limit_exceeded',
  ),
  reasonCodeCase(
    'key reason code is hidden when there is no code',
    reason(null, ' ', 'upstream exploded', 'request'),
    '',
  ),
  sequenceCase(
    'identical reasons are aggregated once at request level',
    detail({}, [
      retryAttempt(1, 'rate_limit_exceeded', 'was rate limited'),
      retryAttempt(2, 'rate_limit_exceeded', 'was rate limited'),
      terminalAttempt(3, 'upstream_host_error', 'upstream exploded'),
    ]),
    [1],
  ),
  sequenceCase(
    'attempt reason equal to the key reason is not repeated',
    detail({}, [terminalAttempt(1, 'a', 'first reason'), terminalAttempt(2, 'b', 'key reason')]),
    [1],
  ),
  sequenceCase(
    'request level reason aggregates identical attempt reasons once',
    detail({ error_code: 'no_available_candidate', error_summary: 'was rate limited' }, [
      retryAttempt(1, 'rate_limit_exceeded', 'was rate limited'),
      retryAttempt(2, 'rate_limit_exceeded', 'was rate limited'),
    ]),
    [],
  ),
  sequenceCase(
    'repeated non key reasons are shown once per distinct reason',
    detail({}, [
      terminalAttempt(1, 'rate_limit_exceeded', 'was rate limited'),
      terminalAttempt(2, 'upstream_timeout', 'upstream timed out'),
      terminalAttempt(3, 'rate_limit_exceeded', 'was rate limited'),
      terminalAttempt(4, 'upstream_host_error', 'upstream exploded'),
    ]),
    [1, 2],
  ),
  sequenceCase(
    'attempts without any reason are not listed',
    detail({}, [terminalAttempt(1, '', ''), terminalAttempt(2, '', '')]),
    [],
    false,
  ),
]
