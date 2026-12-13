import { useEffect, useEffectEvent } from 'react'

import type { ParameterOverrideRuleDto } from '@shared/control/types'
import { serializeRows, type RuleRow } from './parameter-override-rules'

/**
 * Mirrors the classic `watch(rows, { deep, immediate })` publication: publish
 * validity/invalid-edit flags and the serialized rules after every commit.
 * Isolating it in a hook keeps the editor's event handlers pure and makes the
 * notification contract explicit; use the latest callbacks without retriggering on inline functions.
 */
export function useParameterOverridePublication({
  rows,
  valid,
  onChange,
  onValidChange,
  onInvalidEditsChange,
}: {
  rows: RuleRow[]
  valid: boolean
  onChange(value: ParameterOverrideRuleDto[]): void
  onValidChange(value: boolean): void
  onInvalidEditsChange(value: boolean): void
}): void {
  const publish = useEffectEvent(() => {
    onValidChange(valid)
    onInvalidEditsChange(!valid)
    if (valid) onChange(serializeRows(rows))
  })
  useEffect(() => {
    publish()
  }, [rows, valid])
}
