import type { ApiClientWithResponse } from '@shared/http/client'
import { ApiError } from '@shared/http/errors'
import type { MessageId } from '@shared/i18n/message-ids'
import {
  createModelPriceRule,
  deleteModelPriceRule,
  previewModelPriceMatch,
  updateModelPriceRule,
  type ModelPriceMatchPreviewDto,
  type ModelPriceRuleDto,
} from '@shared/control/resources/model-prices'

export interface RuleFormState {
  id: number | null
  channel_id: string
  pattern: string
  priority: string
  input: string
  output: string
  cache_read: string
  cache_write: string
}

export type RuleValidationError = 'patternRequired' | 'priceRequired'

export const ruleValidationMessages: Record<RuleValidationError, MessageId> = {
  patternRequired: 'modelPrices.rules.patternRequired',
  priceRequired: 'modelPrices.rules.priceRequired',
}

export function slotText(value: string | null): string {
  return value ?? '—'
}

export function emptyRuleForm(): RuleFormState {
  return {
    id: null,
    channel_id: '',
    pattern: '',
    priority: '0',
    input: '',
    output: '',
    cache_read: '',
    cache_write: '',
  }
}

export type RuleActionResult = { kind: 'saved' } | { kind: 'duplicate' } | { kind: 'saveFailed' }

function nullableInput(raw: string): string | null {
  const trimmed = raw.trim()
  return trimmed === '' ? null : trimmed
}

export function validateRuleForm(form: RuleFormState): RuleValidationError | null {
  if (form.pattern.trim() === '') return 'patternRequired'
  const input = nullableInput(form.input)
  const output = nullableInput(form.output)
  const cacheRead = nullableInput(form.cache_read)
  const cacheWrite = nullableInput(form.cache_write)
  if (input === null && output === null && cacheRead === null && cacheWrite === null) {
    return 'priceRequired'
  }
  return null
}

export async function persistRule(
  apiClient: ApiClientWithResponse,
  form: RuleFormState,
): Promise<RuleActionResult> {
  const priority = Number.parseInt(form.priority, 10)
  const payload = {
    channel_id: form.channel_id,
    pattern: form.pattern.trim(),
    priority: Number.isFinite(priority) ? priority : 0,
    input: nullableInput(form.input),
    output: nullableInput(form.output),
    cache_read: nullableInput(form.cache_read),
    cache_write: nullableInput(form.cache_write),
    context_tiers: [],
    mode_schedules: {},
  }
  try {
    if (form.id === null) {
      await createModelPriceRule(apiClient, payload)
    } else {
      await updateModelPriceRule(apiClient, form.id, payload)
    }
    return { kind: 'saved' }
  } catch (err) {
    return err instanceof ApiError && err.code === 'MODEL_PRICE_RULE_DUPLICATE'
      ? { kind: 'duplicate' }
      : { kind: 'saveFailed' }
  }
}

export async function removeRuleAction(
  apiClient: ApiClientWithResponse,
  ruleID: number,
): Promise<boolean> {
  try {
    await deleteModelPriceRule(apiClient, ruleID)
    return true
  } catch {
    return false
  }
}

export async function previewRuleAction(
  apiClient: ApiClientWithResponse,
  channelID: string,
  modelID: string,
): Promise<{ result: ModelPriceMatchPreviewDto | null; failed: boolean }> {
  try {
    return { result: await previewModelPriceMatch(apiClient, channelID, modelID), failed: false }
  } catch {
    return { result: null, failed: true }
  }
}

export function ruleToForm(rule: ModelPriceRuleDto): RuleFormState {
  return {
    id: rule.id,
    channel_id: rule.channel_id,
    pattern: rule.pattern,
    priority: String(rule.priority),
    input: rule.prices.input ?? '',
    output: rule.prices.output ?? '',
    cache_read: rule.prices.cache_read ?? '',
    cache_write: rule.prices.cache_write ?? '',
  }
}
