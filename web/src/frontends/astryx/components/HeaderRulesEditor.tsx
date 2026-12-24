import {
  Badge,
  Button,
  Icon,
  IconButton,
  Stack,
  StackItem,
  TextInput,
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core'
import { Plus, X } from 'lucide-react'
import { useId, useMemo, useState } from 'react'

import { useT } from '../app/i18n'
import { useMotionList } from '../theme/use-motion-list'

import type { HeaderRulesDto } from '@shared/control/types'
import {
  type HeaderRuleAction,
  type HeaderRuleValidationError,
  type HeaderRuleValidationPolicy,
} from '@shared/domain/settings/header-rules-validation'

import { createHeaderRows, headerRowErrors, type RuleRow } from './header-rule-rows'
import { monoInputStyle } from './mono-input-style'

// Loaded rows have negative keys; new rows get positive keys on insertion.
let nextRowKey = 1

function compareHeaderNames(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0
}

function normalizeRules(value: HeaderRulesDto): HeaderRulesDto {
  const set = Object.fromEntries(
    Object.entries(value.set).sort(([left], [right]) => compareHeaderNames(left, right)),
  )
  const defaults = Object.fromEntries(
    Object.entries(value.default).sort(([left], [right]) => compareHeaderNames(left, right)),
  )
  const remove = [...value.remove].sort(compareHeaderNames)
  return { set, default: defaults, remove }
}

function rulesFromRows(rows: readonly RuleRow[]): HeaderRulesDto {
  const rules: HeaderRulesDto = { set: {}, default: {}, remove: [] }
  for (const row of rows) {
    if (row.action === 'set') rules.set[row.name] = row.value
    else if (row.action === 'default') rules.default[row.name] = row.value
    else rules.remove.push(row.name)
  }
  return rules
}

function rowsMatchRules(rows: readonly RuleRow[], rules: HeaderRulesDto): boolean {
  const expected = [
    ...Object.entries(rules.set).map(([name, value]) => ({
      action: 'set' as const,
      name,
      value,
    })),
    ...Object.entries(rules.default).map(([name, value]) => ({
      action: 'default' as const,
      name,
      value,
    })),
    ...rules.remove.map((name) => ({ action: 'remove' as const, name, value: '' })),
  ]
  return (
    rows.length === expected.length &&
    rows.every(
      (row, index) =>
        row.action === expected[index].action &&
        row.name === expected[index].name &&
        row.value === expected[index].value,
    )
  )
}

/**
 * Header rules editor — local row state + `published` mirror Vue's
 * rows/publishedRules split: invalid rows stay editable without touching the
 * outer draft, and the outer `onChange` only ever receives normalized, valid
 * rule sets.
 */
export function HeaderRulesEditor({
  value,
  disabled = false,
  removeLabel,
  removeHint,
  showAdd = true,
  validationPolicy = 'request',
  onChange,
  onValidChange,
  onInvalidEditsChange,
}: {
  value: HeaderRulesDto
  disabled?: boolean
  removeLabel?: string
  removeHint?: string
  showAdd?: boolean
  validationPolicy?: HeaderRuleValidationPolicy
  onChange: (value: HeaderRulesDto) => void
  onValidChange?: (valid: boolean) => void
  onInvalidEditsChange?: (invalidEdits: boolean) => void
}) {
  const t = useT()
  const scope = useId()
  const listRef = useMotionList<HTMLDivElement>()

  const [state, setState] = useState(() => {
    const initial = normalizeRules(value)
    return { published: initial, rows: createHeaderRows(initial) }
  })
  const published = state.published
  const rows = state.rows

  const validationErrors = useMemo(
    () => headerRowErrors(rows, validationPolicy),
    [rows, validationPolicy],
  )
  const validationErrorsByRow = useMemo(() => {
    const map = new Map<number, HeaderRuleValidationError>()
    for (const error of validationErrors) {
      if (!map.has(error.rowKey)) map.set(error.rowKey, error)
    }
    return map
  }, [validationErrors])

  const valueJson = JSON.stringify(normalizeRules(value))
  const [lastValueJson, setLastValueJson] = useState(valueJson)
  if (lastValueJson !== valueJson) {
    setLastValueJson(valueJson)
    if (JSON.stringify(normalizeRules(published)) !== valueJson) {
      const external = normalizeRules(value)
      setState({ published: external, rows: createHeaderRows(external) })
    }
  }

  const publish = (nextRows: RuleRow[]): void => {
    const errors = headerRowErrors(nextRows, validationPolicy)
    onValidChange?.(errors.length === 0)
    onInvalidEditsChange?.(errors.length > 0 && !rowsMatchRules(nextRows, published))
    if (errors.length > 0) return
    const next = normalizeRules(rulesFromRows(nextRows))
    setState({ published: next, rows: nextRows })
    onChange(next)
  }

  const applyRows = (nextRows: RuleRow[]): void => {
    setState((current) => ({ ...current, rows: nextRows }))
    publish(nextRows)
  }

  const mutateRow = (key: number, mutate: (row: RuleRow) => void): void => {
    applyRows(
      rows.map((row) => {
        if (row.key !== key) return row
        const next = { ...row }
        mutate(next)
        return next
      }),
    )
  }

  const addRow = (): void => {
    const key = nextRowKey
    nextRowKey = nextRowKey + 1
    applyRows([...rows, { key, action: 'set' as const, name: '', value: '' }])
  }

  const removeRow = (key: number): void => {
    const removedIndex = rows.findIndex((row) => row.key === key)
    const nextRows = rows.filter((row) => row.key !== key)
    applyRows(nextRows)
    if (typeof window === 'undefined' || removedIndex === -1) return
    const nextFocusRow = nextRows[removedIndex] ?? nextRows[removedIndex - 1]
    window.requestAnimationFrame(() => {
      if (nextFocusRow) {
        document.getElementById(`${scope}-header-name-${nextFocusRow.key}`)?.focus()
      } else {
        document.getElementById(`${scope}-header-add`)?.focus()
      }
    })
  }

  const rowError = (row: RuleRow, field: 'name' | 'value'): string | undefined => {
    const error = validationErrorsByRow.get(row.key)
    if (!error || (field === 'value' && error.code !== 'invalid_value')) return undefined
    if (field === 'value') return t(`common.headerRules.errors.${error.code}`)
    if (error.code === 'invalid_value') return undefined
    return t(`common.headerRules.errors.${error.code}`)
  }

  return (
    <Stack as="section" gap={3} aria-label={t('common.headerRules.title')}>
      {rows.length > 0 && (
        <Stack ref={listRef} gap={2}>
          {rows.map((row) => {
            const nameId = `${scope}-header-name-${row.key}`
            const valueId = `${scope}-header-value-${row.key}`
            const nameError = rowError(row, 'name')
            const valueError = row.action !== 'remove' ? rowError(row, 'value') : undefined
            return (
              <Stack key={row.key} direction="horizontal" align="center" wrap="wrap" gap={2}>
                <StackItem size="fill">
                  <TextInput
                    id={nameId}
                    label={t('common.headerRules.name')}
                    isLabelHidden
                    size="sm"
                    width="100%"
                    controlStyle={monoInputStyle}
                    value={row.name}
                    placeholder={t('common.headerRules.name')}
                    autoComplete="off"
                    hasSpellCheck={false}
                    isDisabled={disabled}
                    status={
                      nameError !== undefined ? { type: 'error', message: nameError } : undefined
                    }
                    statusVariant="tooltip"
                    onChange={(value) =>
                      mutateRow(row.key, (next) => {
                        next.name = value
                      })
                    }
                  />
                </StackItem>

                <ToggleButtonGroup
                  type="single"
                  value={row.action}
                  label={t('common.headerRules.action')}
                  size="sm"
                  isDisabled={disabled}
                  onChange={(next) => {
                    if (next === null || next === row.action) return
                    mutateRow(row.key, (current) => {
                      current.action = next as HeaderRuleAction
                      if (current.action === 'remove') current.value = ''
                    })
                  }}
                >
                  <ToggleButton value="set" label={t('common.headerRules.set')} />
                  {validationPolicy === 'request' && (
                    <ToggleButton value="default" label={t('common.headerRules.default')} />
                  )}
                  <ToggleButton
                    value="remove"
                    label={removeLabel ?? t('common.headerRules.remove')}
                  />
                </ToggleButtonGroup>

                <StackItem size="fill">
                  {row.action === 'set' || row.action === 'default' ? (
                    <TextInput
                      id={valueId}
                      label={t('common.headerRules.value')}
                      isLabelHidden
                      type="text"
                      size="sm"
                      width="100%"
                      controlStyle={monoInputStyle}
                      value={row.value}
                      placeholder={t('common.headerRules.value')}
                      autoComplete="off"
                      hasSpellCheck={false}
                      isDisabled={disabled}
                      status={
                        valueError !== undefined
                          ? { type: 'error', message: valueError }
                          : undefined
                      }
                      statusVariant="tooltip"
                      onChange={(value) =>
                        mutateRow(row.key, (next) => {
                          next.value = value
                        })
                      }
                    />
                  ) : (
                    <Badge
                      variant="warning"
                      label={removeHint ?? t('common.headerRules.removeHint')}
                    />
                  )}
                </StackItem>

                <IconButton
                  type="button"
                  variant="ghost"
                  size="sm"
                  label={t('common.headerRules.delete')}
                  icon={<Icon icon={X} size="sm" />}
                  isDisabled={disabled}
                  onClick={() => removeRow(row.key)}
                />
              </Stack>
            )
          })}
        </Stack>
      )}
      {showAdd && (
        <Stack direction="horizontal">
          <Button
            id={`${scope}-header-add`}
            variant="ghost"
            size="sm"
            isDisabled={disabled}
            icon={<Icon icon={Plus} size="sm" />}
            label={t('common.headerRules.add')}
            onClick={addRow}
          />
        </Stack>
      )}
    </Stack>
  )
}
