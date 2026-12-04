export function isValidUpstreamBaseURL(value: string): boolean {
  try {
    const parsed = new URL(value.trim())
    return (
      (parsed.protocol === 'http:' || parsed.protocol === 'https:') &&
      parsed.hostname !== '' &&
      parsed.username === '' &&
      parsed.password === '' &&
      parsed.search === '' &&
      !value.trim().endsWith('?') &&
      parsed.hash === ''
    )
  } catch {
    return false
  }
}

const versionPathSegmentPattern = /^v\d+[a-z]*$/i

function versionPathSegment(value: string): string | null {
  try {
    const parsed = new URL(value.trim())
    const segments = parsed.pathname.split('/').filter(Boolean)
    for (let index = segments.length - 1; index >= 0; index -= 1) {
      const segment = segments[index]
      if (versionPathSegmentPattern.test(segment)) return segment.toLowerCase()
    }
  } catch {
    return null
  }
  return null
}

/**
 * Compares only the version-like path shape of two valid upstream URLs.
 * For versioned model-list paths, an omitted version is equivalent to `/v1`.
 */
export function hasUpstreamBaseURLVersionMismatch(
  reference: string,
  value: string,
  channelId = '',
): boolean {
  if (!isValidUpstreamBaseURL(reference) || !isValidUpstreamBaseURL(value)) return false
  const impliedVersion = expectsVersionedModelListPath(channelId) ? 'v1' : null
  return (
    (versionPathSegment(reference) ?? impliedVersion) !==
    (versionPathSegment(value) ?? impliedVersion)
  )
}
/** Model discovery always issues `GET`; only the URL shape varies per channel. */
export interface ModelListRequestPreviewInput {
  channelId: string
  /** Typed `base_url` draft value; whitespace-only counts as absent. */
  baseURL?: string
  /** Channel `default_base_url`, used when no base URL has been typed yet. */
  defaultBaseURL?: string
}

/**
 * Channels served by a provider-specific endpoint. The backend never derives a
 * typed list-models URL for them (`convertedListModelsTarget` returns empty), so
 * no accurate preview exists.
 */
const unverifiableChannelIds = new Set(['azure_openai', 'aws_bedrock', 'google_vertex'])

/**
 * Channels that append `/models` to the configured API prefix. For these the
 * backend passes the configured base URL through untouched and drops the `/v1`
 * from the request path (`passthroughPath = strings.TrimPrefix(path, "/v1")`).
 */
const compatibleChannelIds = new Set([
  'openai_compatible',
  'alibaba',
  'cerebras',
  'cohere',
  'huggingface',
  'mistral',
  'moonshotai',
  'nebius',
  'parasail',
  'siliconflow',
  'volcengine',
  'wafer',
  'zhipuai',
])

/** Channels that append the bare `/models` resource path to their base URL. */
const bareModelsChannelIds = new Set(['gemini', 'deepseek'])

const gatewayChannelIds = new Set([
  'gpt_load',
  'newapi',
  'cliproxyapi',
  'sub2api',
  'multi_protocol',
  'opencode_go',
  'opencode_zen',
])

const versionedModelListChannelIds = new Set(['openai', 'anthropic', 'openrouter', 'groq', 'xai'])

export function expectsVersionedModelListPath(channelId: string): boolean {
  return gatewayChannelIds.has(channelId) || versionedModelListChannelIds.has(channelId)
}

export function hasGatewayBaseURLVersionSuffix(channelId: string, baseURL: string): boolean {
  return (
    gatewayChannelIds.has(channelId) &&
    isValidUpstreamBaseURL(baseURL) &&
    /\/(?:v1|v1beta)\/*$/i.test(new URL(baseURL).pathname)
  )
}

function trimTrailingSlashes(value: string): string {
  return value.replace(/\/+$/u, '')
}

/**
 * Returns the upstream endpoint used for the first model discovery page, or
 * `null` when the backend target cannot be derived from the draft alone.
 */
export function previewModelListRequestURL(input: ModelListRequestPreviewInput): string | null {
  const { channelId } = input
  if (unverifiableChannelIds.has(channelId)) return null
  const typed = input.baseURL?.trim() ?? ''
  const fallback = input.defaultBaseURL?.trim() ?? ''
  const base = typed || fallback
  if (!isValidUpstreamBaseURL(base)) return null
  const root = trimTrailingSlashes(base)

  if (compatibleChannelIds.has(channelId) || bareModelsChannelIds.has(channelId)) {
    return `${root}/models`
  }
  if (expectsVersionedModelListPath(channelId)) {
    const versionedRoot = /\/v1$/iu.test(root)
      ? root.replace(/(?:\/v1)+(\/v1)$/iu, '$1')
      : `${root}/v1`
    return `${versionedRoot}/models`
  }
  return null
}

/**
 * How much a discovered base URL suggestion proves about the suggested target.
 * `verified` means the target answered with a parseable model list; `unverified`
 * means the candidate returned 401 or 403 without confirming the model-list
 * endpoint; `unknown` covers anything else.
 */
export type BaseURLSuggestionStatus = 'verified' | 'unverified' | 'unknown'

export function classifyBaseURLSuggestion(statusCode: number): BaseURLSuggestionStatus {
  if (statusCode === 200) return 'verified'
  if (statusCode === 401 || statusCode === 403) return 'unverified'
  return 'unknown'
}
