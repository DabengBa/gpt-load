import type { MessageId } from '@shared/i18n/message-ids'
import type { CORSConfigDto } from '@shared/control/resources/settings'

export type CORSListKey =
  'allowed_origins' | 'allowed_methods' | 'allowed_headers' | 'exposed_headers'

export function splitList(value: string): string[] {
  if (value.trim() === '') return []
  return value.split(',').map((entry) => entry.trim())
}

function unique(values: string[], caseInsensitive = false): boolean {
  const normalized = values.map((value) => (caseInsensitive ? value.toLowerCase() : value))
  return new Set(normalized).size === normalized.length
}

function validHTTPToken(value: string): boolean {
  return value.length > 0 && /^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/u.test(value)
}

function validOrigin(value: string): boolean {
  if (value === '*' || value === 'null') return true
  return (
    value === value.trim() &&
    !value.includes('@') &&
    /^[A-Za-z][A-Za-z0-9+.-]*:\/\/[^/?#\s,]+$/u.test(value)
  )
}

function validHeaderList(values: string[], required: boolean): boolean {
  if (required && values.length === 0) return false
  return (
    unique(values, true) &&
    values.every((value) => value === '*' || validHTTPToken(value)) &&
    (!values.includes('*') || values.length === 1)
  )
}

export interface CORSFieldErrors {
  originsError?: string
  methodsError?: string
  headersError?: string
  exposedHeadersError?: string
  maxAgeError?: string
}

export function corsFieldErrors(
  cors: CORSConfigDto,
  t: (id: MessageId) => string,
): CORSFieldErrors {
  const origins = cors.allowed_origins
  const originsError =
    (cors.enabled && origins.length === 0) ||
    !unique(origins) ||
    origins.some((value) => !validOrigin(value)) ||
    (origins.includes('*') && origins.length > 1) ||
    (origins.includes('*') && cors.allow_credentials)
      ? t('settings.browserAccess.errors.origins')
      : undefined

  const methods = cors.allowed_methods
  const methodsError =
    (cors.enabled && methods.length === 0) ||
    !unique(methods, true) ||
    !methods.every((method) => method !== '*' && validHTTPToken(method))
      ? t('settings.browserAccess.errors.methods')
      : undefined

  const headersError = !validHeaderList(cors.allowed_headers, cors.enabled)
    ? t('settings.browserAccess.errors.headers')
    : undefined
  const exposedHeadersError =
    !validHeaderList(cors.exposed_headers, false) ||
    (cors.allow_credentials && cors.exposed_headers.includes('*'))
      ? t('settings.browserAccess.errors.headers')
      : undefined
  const maxAgeError =
    Number.isSafeInteger(cors.max_age) && cors.max_age >= 0
      ? undefined
      : t('settings.browserAccess.errors.maxAge')

  return { originsError, methodsError, headersError, exposedHeadersError, maxAgeError }
}
