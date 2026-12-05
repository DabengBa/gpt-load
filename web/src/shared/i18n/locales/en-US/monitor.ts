import modelProbe from './monitor-modelProbe'
import usage from './monitor-usage'
import schedule from './monitor-schedule'
import logsBefore from './monitor-logs-content'
import logsAfter from './monitor-logs-after'

export default {
  monitor: {
    title: 'Monitor',
    help: 'View description',
    scrollHint: 'Scroll horizontally to inspect every column.',
    ...modelProbe,
    modelFingerprint: {
      title: 'Model fingerprint',
      description: 'Runs challenges through this model’s route and analyzes the responses locally.',
      button: 'Fingerprint',
      draftHint: 'Save this model row before fingerprinting it',
      loading: 'Fingerprinting…',
      requestFailed: 'Fingerprint detection failed; try again.',
      retry: 'Retry',
      close: 'Close',
      unknownValue: '—',
      notice:
        'Ranking is limited to the reference bank, not proof of identity. A probability, when available, is a closed-set probability.',
      decision: {
        scored: 'Scored',
        partial: 'Partial ranking (probability unavailable)',
        unscorable: 'Not enough valid samples',
        not_model: 'Response does not resemble a model reply',
      },
      candidatesTitle: 'Candidates',
      rankingInfo: 'About these rankings',
      rankingScoreTitle: 'Score',
      probabilityAndScore: 'Probability / Score',
      probabilityUnavailable: 'Probability unavailable',
      rankingScore: 'Ranking score: {score}',
      evidence: 'Attribution used {used}/{total} usable outputs',
      challenge: {
        title: 'Challenge runs',
        succeeded: 'Succeeded',
        failed: 'Failed',
        retry: 'Retry challenge',
        log: 'View log',
        noLog: 'No request log was recorded',
        summary: '{succeeded}/{total} challenges succeeded',
      },
      failure: {
        disabled: 'Fingerprint detection is unavailable; try again later.',
        misconfigured: 'Fingerprint detection is unavailable; try again later.',
        unavailable: 'Fingerprint detection is temporarily unavailable; try again later.',
        analysis_rejected:
          'The detector rejected the submitted outputs, so no attribution was produced.',
        analysis_unavailable:
          'The detector could not analyze the outputs; executed challenges remain available in the logs.',
        no_usable_outputs:
          'The challenges produced no usable output, so no attribution was produced.',
        no_active_credential: 'The group has no schedulable credential right now.',
        unsupported_target: 'This group or model does not support fingerprint detection.',
        failed: 'Fingerprint detection failed; try again.',
      },
      fields: {
        decision: 'Result',
        group: 'Group',
        model: 'Model',
        prediction: 'Predicted model',
        probability: 'Probability',
        detectedAt: 'Detected at',
        logId: 'Request ID',
      },
      contextCheck: {
        title: 'Context fidelity',

        status: {
          no_anomaly: 'No anomaly',
          suspected_injection: 'Suspected extra context',
          unavailable: 'Unavailable',
        },
        fields: {
          expectedInputTokens: 'Expected input tokens',
          reportedInputTokens: 'Reported input tokens',
          delta: 'Delta',
        },
      },
    },
    ...usage,
    ...schedule,
    logs: {
      ...logsBefore,
      operation: {
        chat_completion: 'Chat completion',
        responses_create: 'Create response',
        responses_retrieve: 'Retrieve response',
        responses_delete: 'Delete response',
        responses_cancel: 'Cancel response',
        responses_input_items: 'List input items',
        responses_compact: 'Compact response',
        responses_input_tokens: 'Count input tokens',
        count_tokens: 'Count tokens',
        responses_passthrough: 'Responses resource passthrough',
        images_generate: 'Generate image',
        images_edit: 'Edit image',
        embeddings_create: 'Create embeddings',
        rerank: 'Rerank documents',
        list_models: 'List models',
        probe: 'Health probe',
        modeltrace: 'Model fingerprint',
      },
      ...logsAfter,
    },
  },
} as const
