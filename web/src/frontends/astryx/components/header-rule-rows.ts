import type { HeaderRulesDto } from '@shared/control/types'
import {
  validateHeaderRuleRows,
  type HeaderRuleAction,
  type HeaderRuleValidationPolicy,
} from '@shared/domain/settings/header-rules-validation'

export interface RuleRow {
  key: number
  action: HeaderRuleAction
  name: string
  value: string
}

export function createHeaderRows(source: HeaderRulesDto): RuleRow[] {
  const entries = Object.entries(source.set)
  const defaults = Object.entries(source.default)
  return [
    ...entries.map(([name, headerValue], index) => ({
      key: -index - 1,
      action: 'set' as const,
      name,
      value: headerValue,
    })),
    ...defaults.map(([name, headerValue], index) => ({
      key: -entries.length - index - 1,
      action: 'default' as const,
      name,
      value: headerValue,
    })),
    ...source.remove.map((name, index) => ({
      key: -entries.length - defaults.length - index - 1,
      action: 'remove' as const,
      name,
      value: '',
    })),
  ]
}

export function headerRowErrors(rows: readonly RuleRow[], policy: HeaderRuleValidationPolicy) {
  return validateHeaderRuleRows(
    rows.map(({ key, ...row }) => ({ rowKey: key, ...row })),
    policy,
  )
}

export function validHeaderRules(value: HeaderRulesDto, policy: HeaderRuleValidationPolicy) {
  return headerRowErrors(createHeaderRows(value), policy).length === 0
}
