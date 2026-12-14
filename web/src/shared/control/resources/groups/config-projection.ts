import type {
  ChannelParamsDto,
  GroupEffectiveConfigDto,
  GroupRuntimeConfigDto,
  HeaderRulesDto,
  ParameterJSONValue,
  ParameterOverrideMatchDto,
  ParameterOverrideRuleDto,
} from '@shared/control/types'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEnum,
  projectFiniteNumber,
  projectHTTPURL,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import { InvalidResponseError } from '@shared/http/errors'
import { isJSONSafeNumber } from '@shared/lib/json-number'
import { enabledDataProtocols } from '@shared/control/protocols'
import { groupRuntimeSettingFields, runtimeSettingFields } from './contracts'
import { extractSiteRootUrl } from '@shared/domain/groups/settings/group-settings-patch'

export function projectNonBlankString(value: unknown): string {
  const result = projectString(value)
  if (result.trim().length === 0) throw new InvalidResponseError()
  return result
}

export function projectChannelParams(value: unknown): ChannelParamsDto {
  const record = projectRecord(value)
  const params: ChannelParamsDto = {}
  for (const [key, paramValue] of Object.entries(record)) {
    if (key !== key.trim() || !/^[a-z][a-z0-9_]*$/u.test(key)) throw new InvalidResponseError()
    params[key] = projectString(paramValue)
  }
  return params
}

function projectHeaderRules(value: unknown): HeaderRulesDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['set', 'default', 'remove'])
  const setRecord = record.set === undefined ? {} : projectRecord(record.set)
  const set: Record<string, string> = {}
  for (const [name, headerValue] of Object.entries(setRecord)) {
    if (name.trim().length === 0) throw new InvalidResponseError()
    set[name] = projectString(headerValue, { allowEmpty: true })
  }
  const defaultRecord = record.default === undefined ? {} : projectRecord(record.default)
  const defaults: Record<string, string> = {}
  for (const [name, headerValue] of Object.entries(defaultRecord)) {
    if (name.trim().length === 0) throw new InvalidResponseError()
    defaults[name] = projectString(headerValue, { allowEmpty: true })
  }
  return {
    set,
    default: defaults,
    remove: record.remove === undefined ? [] : projectArray(record.remove, projectNonBlankString),
  }
}

function projectParameterJSONValue(value: unknown, depth = 0): ParameterJSONValue {
  if (depth > 64) throw new InvalidResponseError()
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value
  if (typeof value === 'number') {
    const number = projectFiniteNumber(value)
    if (!isJSONSafeNumber(number)) throw new InvalidResponseError()
    return number
  }
  if (Array.isArray(value)) return value.map((item) => projectParameterJSONValue(item, depth + 1))
  const record = projectRecord(value)
  return Object.fromEntries(
    Object.entries(record).map(([key, nested]) => [
      key,
      projectParameterJSONValue(nested, depth + 1),
    ]),
  )
}

function projectParameterOverrideMatch(value: unknown): ParameterOverrideMatchDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['protocol', 'model'])
  const result: ParameterOverrideMatchDto = {}
  if (Object.prototype.hasOwnProperty.call(record, 'protocol'))
    result.protocol = projectEnum(record.protocol, enabledDataProtocols)
  if (Object.prototype.hasOwnProperty.call(record, 'model'))
    result.model = projectString(record.model, { allowEmpty: true })
  return result
}

function projectParameterOverrideRule(value: unknown): ParameterOverrideRuleDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['match', 'set', 'remove'])
  const result: ParameterOverrideRuleDto = {
    match: Object.prototype.hasOwnProperty.call(record, 'match')
      ? projectParameterOverrideMatch(record.match)
      : {},
  }
  if (Object.prototype.hasOwnProperty.call(record, 'set')) {
    const set = projectRecord(record.set)
    result.set = Object.fromEntries(
      Object.entries(set).map(([key, nested]) => [key, projectParameterJSONValue(nested, 1)]),
    )
  }
  if (Object.prototype.hasOwnProperty.call(record, 'remove'))
    result.remove = projectArray(record.remove, (path) => projectString(path, { allowEmpty: true }))
  return result
}

function projectParameterOverrides(value: unknown): ParameterOverrideRuleDto[] {
  return projectArray(value, projectParameterOverrideRule)
}

export function projectRuntimeConfig(value: unknown, complete: false): GroupRuntimeConfigDto
export function projectRuntimeConfig(value: unknown, complete: true): GroupEffectiveConfigDto
export function projectRuntimeConfig(
  value: unknown,
  complete: boolean,
): GroupRuntimeConfigDto | GroupEffectiveConfigDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, complete ? runtimeSettingFields : groupRuntimeSettingFields)
  const result: GroupRuntimeConfigDto = {}

  for (const field of ['first_byte_timeout', 'request_timeout', 'stream_idle_timeout'] as const) {
    if (complete || Object.prototype.hasOwnProperty.call(record, field)) {
      result[field] = projectSafeInteger(record[field], { minimum: 1 })
    }
    if (complete || Object.prototype.hasOwnProperty.call(record, 'stream_total_timeout')) {
      result.stream_total_timeout = projectSafeInteger(record.stream_total_timeout, {
        minimum: 0,
        maximum: 9_223_372_036,
      })
    }
  }
  if (complete || Object.prototype.hasOwnProperty.call(record, 'blacklist_threshold')) {
    result.blacklist_threshold = projectSafeInteger(record.blacklist_threshold, { minimum: 0 })
  }
  if (complete || Object.prototype.hasOwnProperty.call(record, 'header_rules')) {
    result.header_rules = projectHeaderRules(record.header_rules)
  }
  if (complete || Object.prototype.hasOwnProperty.call(record, 'affinity_enabled')) {
    result.affinity_enabled = projectBoolean(record.affinity_enabled)
  }
  if (complete || Object.prototype.hasOwnProperty.call(record, 'responses_websocket_enabled')) {
    result.responses_websocket_enabled = projectBoolean(record.responses_websocket_enabled)
  }
  if (
    complete ||
    Object.prototype.hasOwnProperty.call(record, 'responses_reasoning_status_filter_enabled')
  ) {
    result.responses_reasoning_status_filter_enabled = projectBoolean(
      record.responses_reasoning_status_filter_enabled,
    )
  }
  if (!complete && Object.prototype.hasOwnProperty.call(record, 'parameter_overrides')) {
    result.parameter_overrides = projectParameterOverrides(record.parameter_overrides)
  }
  return result as GroupRuntimeConfigDto | GroupEffectiveConfigDto
}

export function projectNullableHTTPURL(value: unknown): string | null {
  if (value === null) return null
  if (typeof value === 'string' && value === value.trim() && extractSiteRootUrl(value)) return value
  return projectHTTPURL(value)
}

/** Balances can go negative on the upstream site, so only nullability and finiteness are enforced. */
export function projectNullableFiniteNumber(value: unknown): number | null {
  return value === null ? null : projectFiniteNumber(value)
}

/** `site_root_url` is derived from the provider URL, so it is either empty or an http(s) root. */
export function projectSiteRootURL(value: unknown): string {
  if (value === '') return ''
  if (typeof value === 'string' && value === value.trim() && extractSiteRootUrl(value)) return value
  return projectHTTPURL(value)
}
