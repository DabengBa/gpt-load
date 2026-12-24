import { Button, Icon, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { ArrowDown, Plus } from 'lucide-react'
import { useId, useRef, useState, type Dispatch, type SetStateAction } from 'react'

import type {
  AccessProtocol,
  GroupModelItemDto,
  ParameterOverrideRuleDto,
} from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'
import { expandParameterSet, flattenParameterSet } from '@shared/lib/parameter-paths'
import {
  inferValueKind,
  parameterValueKinds,
  type ParameterValueKind,
} from '@shared/lib/parameter-values'

import { useT } from '../../../app/i18n'
import { useMotionList } from '../../../theme/use-motion-list'
import type { ParameterRuleOptions } from './ParameterOverrideRuleParams'
import { ParameterOverrideRuleCard } from './ParameterOverrideRuleCard'
import {
  collectErrors,
  createRows,
  createSetParam,
  matchCount,
  rulesValid,
  serializeRows,
  setEntries,
  summarizeRules,
  switchBlockedByRule,
  tryParseSetText,
  type ParamRow,
  type RuleErrors,
  type RuleRow,
  type RuleSummary,
} from './parameter-override-rules'

function useRuleMutations(
  rows: RuleRow[],
  errorsByRule: Map<number, RuleErrors>,
  switchBlocked: Map<number, boolean>,
  setRows: Dispatch<SetStateAction<RuleRow[]>>,
  newKey: () => number,
  setMoveAnnouncement: (value: string) => void,
  publish: (nextRows: RuleRow[], valid: boolean) => void,
  t: ReturnType<typeof useT>,
) {
  function commit(next: RuleRow[]): void {
    setRows(next)
    publish(next, rulesValid(collectErrors(next, t)))
  }
  function mutateRows(mutate: (draft: RuleRow[]) => void): void {
    const next = rows.map((row) => ({
      ...row,
      params: row.params.map((param) => ({ ...param })),
    }))
    mutate(next)
    commit(next)
  }

  function updateRule(key: number, patch: Partial<RuleRow>): void {
    mutateRows((draft) => {
      const row = draft.find((item) => item.key === key)
      if (row) Object.assign(row, patch)
    })
  }

  function updateParam(rowKey: number, paramKey: number, patch: Partial<ParamRow>): void {
    mutateRows((draft) => {
      const param = draft
        .find((item) => item.key === rowKey)
        ?.params.find((item) => item.key === paramKey)
      if (param) Object.assign(param, patch)
    })
  }

  function addRule(): void {
    const key = newKey()
    const paramKey = newKey()
    const next: RuleRow[] = [
      ...rows,
      {
        key,
        open: true,
        protocol: '',
        model: '',
        json: false,
        params: [
          { key: paramKey, op: 'set', path: '', valueText: '', kind: 'text', kindPinned: false },
        ],
        setText: '',
      },
    ]
    commit(next)
  }

  function copyRule(index: number): void {
    // Derive the cloned row from the current render snapshot so all keys are
    // allocated before the state updater runs.
    const source = rows[index]
    if (!source) return
    const clone: RuleRow = {
      key: newKey(),
      open: true,
      protocol: source.protocol,
      model: source.model,
      json: source.json,
      params: source.params.map((param) => ({ ...param, key: newKey() })),
      setText: source.setText,
    }
    const next = [...rows]
    next.splice(index + 1, 0, clone)
    commit(next)
  }

  function moveRule(index: number, offset: -1 | 1): void {
    const target = index + offset
    if (target < 0 || target >= rows.length) return
    const next = [...rows]
    const [row] = next.splice(index, 1)
    if (!row) return
    next.splice(target, 0, row)
    commit(next)
    setMoveAnnouncement(
      t('group.settings.parameterOverrides.moved', { position: index + offset + 1 }),
    )
  }

  function removeRule(index: number): void {
    const next = rows.filter((_, rowIndex) => rowIndex !== index)
    commit(next)
  }

  /** 新增行追加末尾，切换动作原地不动：行序不参与语义，不该跳走。 */
  function addParam(row: RuleRow): void {
    const key = newKey()
    mutateRows((draft) => {
      const target = draft.find((item) => item.key === row.key)
      target?.params.push({
        key,
        op: row.json ? 'remove' : 'set',
        path: '',
        valueText: '',
        kind: 'text',
        kindPinned: false,
      })
    })
  }

  function setParamOp(row: RuleRow, param: ParamRow, value: string): void {
    if (value !== 'set' && value !== 'remove') return
    updateParam(row.key, param.key, {
      op: value,
      ...(value === 'remove' ? { valueText: '', kind: 'text' as const, kindPinned: false } : {}),
    })
  }

  function setParamKind(row: RuleRow, param: ParamRow, value: string): void {
    if (!(parameterValueKinds as readonly string[]).includes(value)) return
    const kind = value as ParameterValueKind
    updateParam(row.key, param.key, {
      kind,
      kindPinned: true,
      ...(kind === 'boolean' && param.valueText.trim() !== 'false' ? { valueText: 'true' } : {}),
    })
  }

  function setParamValue(row: RuleRow, param: ParamRow, text: string): void {
    updateParam(row.key, param.key, {
      valueText: text,
      ...(param.kindPinned ? {} : { kind: inferValueKind(text) }),
    })
  }

  function removeParam(row: RuleRow, key: number): void {
    mutateRows((draft) => {
      const target = draft.find((item) => item.key === row.key)
      if (target) target.params = target.params.filter((param) => param.key !== key)
    })
  }

  function toggleJSON(row: RuleRow): void {
    if (switchBlocked.get(row.key)) return
    if (row.json) {
      const parsed = tryParseSetText(row.setText)
      if (!parsed) return
      const removeParams = row.params.filter(({ op }) => op === 'remove')
      const parsedParams = flattenParameterSet(parsed).map((entry) =>
        createSetParam(entry, newKey()),
      )
      updateRule(row.key, {
        params: [...parsedParams, ...removeParams],
        json: false,
      })
      return
    }
    const entries = setEntries(row)
    if (entries === undefined) return
    const set = expandParameterSet(entries)
    updateRule(row.key, {
      setText: Object.keys(set).length > 0 ? JSON.stringify(set, null, 2) : '',
      json: true,
    })
  }

  function formatSetText(row: RuleRow): void {
    const parsed = tryParseSetText(row.setText)
    if (parsed)
      updateRule(row.key, {
        setText: Object.keys(parsed).length > 0 ? JSON.stringify(parsed, null, 2) : '',
      })
  }

  return {
    updateRule,
    updateParam,
    addRule,
    copyRule,
    moveRule,
    removeRule,
    addParam,
    setParamOp,
    setParamKind,
    setParamValue,
    removeParam,
    toggleJSON,
    formatSetText,
  }
}

export function ParameterOverrideRulesEditor({
  value,
  protocols,
  models,
  disabled = false,
  onChange,
  onValidChange,
  onInvalidEditsChange,
}: {
  value: ParameterOverrideRuleDto[]
  protocols: AccessProtocol[]
  models: GroupModelItemDto[]
  disabled?: boolean
  onChange: (value: ParameterOverrideRuleDto[]) => void
  onValidChange: (value: boolean) => void
  onInvalidEditsChange: (value: boolean) => void
}) {
  const t = useT()
  const instanceId = useId()
  // Handler-allocated keys come from this ref (event handlers may mutate refs).
  // Seeded rows get deterministic negative keys derived from their index —
  // createRows also runs during render (useState init),
  // where ref access is forbidden.
  const nextKeyRef = useRef(1)

  function newKey(): number {
    const key = nextKeyRef.current
    nextKeyRef.current = nextKeyRef.current + 1
    return key
  }

  const [rows, setRows] = useState<RuleRow[]>(() => createRows(value))
  const [moveAnnouncement, setMoveAnnouncement] = useState('')

  const modelSuggestions = [...new Set(models.map(({ client_model }) => client_model))].sort(
    (left, right) => left.localeCompare(right),
  )
  const availableProtocols = (() => {
    const values = new Set<AccessProtocol>(protocols)
    for (const row of rows) {
      if (row.protocol) values.add(row.protocol as AccessProtocol)
    }
    return [...values]
  })()
  const protocolOptions = [
    { value: '', label: t('group.settings.parameterOverrides.allProtocols') },
    ...availableProtocols.map((value) => ({ value, label: value })),
  ]
  const opOptions = [
    { value: 'set', label: t('group.settings.parameterOverrides.opSet') },
    { value: 'remove', label: t('group.settings.parameterOverrides.opRemove') },
  ]
  const kindOptions = parameterValueKinds.map((kind) => ({
    value: kind,
    label: t(`group.settings.parameterOverrides.kind.${kind}` as MessageId),
  }))
  const booleanOptions = [
    { value: 'true', label: 'true' },
    { value: 'false', label: 'false' },
  ]
  const ruleOptions = {
    protocols: protocolOptions,
    operations: opOptions,
    kinds: kindOptions,
    booleans: booleanOptions,
  }

  /** Card copy never needs interpolation, so it gets the message id alone. */
  function translate(id: MessageId): string {
    return t(id)
  }

  const errorsByRule = collectErrors(rows, t)

  const summaryByRule = summarizeRules(rows)

  function publish(next: RuleRow[], valid: boolean): void {
    onValidChange(valid)
    onInvalidEditsChange(!valid)
    if (valid) onChange(serializeRows(next))
  }
  const switchBlocked = switchBlockedByRule(rows, errorsByRule)
  const {
    updateRule,
    updateParam,
    addRule,
    copyRule,
    moveRule,
    removeRule,
    addParam,
    setParamOp,
    setParamKind,
    setParamValue,
    removeParam,
    toggleJSON,
    formatSetText,
  } = useRuleMutations(
    rows,
    errorsByRule,
    switchBlocked,
    setRows,
    newKey,
    setMoveAnnouncement,
    publish,

    t,
  )

  const modelMatchCounts = new Map(
    rows.map((row) => [row.key, matchCount(row.model, modelSuggestions)] as const),
  )

  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.root}>
      <Text as="div" type="inherit" display="block" xstyle={styles.bar}>
        <Text as="span" type="inherit" xstyle={styles.order}>
          <Icon icon={ArrowDown} size="xsm" />
          {t('group.settings.parameterOverrides.order')}
        </Text>
        <Button
          size="sm"
          isDisabled={disabled}
          onClick={addRule}
          icon={<Icon icon={Plus} size="sm" />}
          label={t('group.settings.parameterOverrides.addRule')}
        />
      </Text>

      <Text as="p" display="block" xstyle={styles.srOnly} aria-live="polite">
        {moveAnnouncement}
      </Text>

      <RulesList
        rows={rows}
        instanceId={instanceId}
        disabled={disabled}
        errorsByRule={errorsByRule}
        summaryByRule={summaryByRule}
        modelMatchCounts={modelMatchCounts}
        switchBlocked={switchBlocked}
        options={ruleOptions}
        translate={translate}
        updateRule={updateRule}
        updateParam={updateParam}
        setParamOp={setParamOp}
        setParamKind={setParamKind}
        setParamValue={setParamValue}
        removeParam={removeParam}
        addParam={addParam}
        toggleJSON={toggleJSON}
        formatSetText={formatSetText}
        moveRule={moveRule}
        copyRule={copyRule}
        removeRule={removeRule}
      />

      <datalist id={`${instanceId}-models`}>
        {modelSuggestions.map((model) => (
          <option key={model} value={model} />
        ))}
      </datalist>
    </Text>
  )
}

interface RulesListProps {
  rows: RuleRow[]
  instanceId: string
  disabled: boolean
  errorsByRule: Map<number, RuleErrors>
  summaryByRule: Map<number, RuleSummary>
  modelMatchCounts: Map<number, number | undefined>
  switchBlocked: Map<number, boolean>
  options: ParameterRuleOptions
  translate: (id: MessageId) => string
  updateRule: (key: number, patch: Partial<RuleRow>) => void
  updateParam: (rowKey: number, paramKey: number, patch: Partial<ParamRow>) => void
  setParamOp: (row: RuleRow, param: ParamRow, value: string) => void
  setParamKind: (row: RuleRow, param: ParamRow, value: string) => void
  setParamValue: (row: RuleRow, param: ParamRow, text: string) => void
  removeParam: (row: RuleRow, key: number) => void
  addParam: (row: RuleRow) => void
  toggleJSON: (row: RuleRow) => void
  formatSetText: (row: RuleRow) => void
  moveRule: (index: number, offset: -1 | 1) => void
  copyRule: (index: number) => void
  removeRule: (index: number) => void
}

function RulesList({
  rows,
  instanceId,
  disabled,
  errorsByRule,
  summaryByRule,
  modelMatchCounts,
  switchBlocked,
  options,
  translate,
  updateRule,
  updateParam,
  setParamOp,
  setParamKind,
  setParamValue,
  removeParam,
  addParam,
  toggleJSON,
  formatSetText,
  moveRule,
  copyRule,
  removeRule,
}: RulesListProps) {
  const listRef = useMotionList<HTMLDivElement>()
  return (
    <>
      {rows.length === 0 ? (
        <Text as="p" display="block" xstyle={styles.empty}>
          {translate('group.settings.parameterOverrides.empty')}
        </Text>
      ) : (
        <Text as="div" type="inherit" display="block" ref={listRef} xstyle={styles.list}>
          {rows.map((row, index) => (
            <ParameterOverrideRuleCard
              key={row.key}
              row={row}
              index={index}
              count={rows.length}
              instanceId={instanceId}
              disabled={disabled}
              errors={errorsByRule.get(row.key)}
              summary={summaryByRule.get(row.key)}
              matches={modelMatchCounts.get(row.key)}
              switchBlocked={switchBlocked.get(row.key) === true}
              options={options}
              tr={translate}
              onToggleOpen={(target) => updateRule(target.key, { open: !target.open })}
              onUpdateRule={updateRule}
              onUpdateParam={updateParam}
              onSetParamOp={setParamOp}
              onSetParamKind={setParamKind}
              onSetParamValue={setParamValue}
              onRemoveParam={removeParam}
              onAddParam={addParam}
              onToggleJSON={toggleJSON}
              onFormatSetText={formatSetText}
              onMove={moveRule}
              onCopy={copyRule}
              onRemove={removeRule}
            />
          ))}
        </Text>
      )}
    </>
  )
}

const styles = stylex.create({
  bar: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-4)',
  },
  empty: {
    margin: 0,
    borderWidth: '1px',
    borderStyle: 'dashed',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingTop: '12px',
    paddingBottom: '12px',
    paddingLeft: '14px',
    paddingRight: '14px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-meta)',
  },
  list: {
    display: 'grid',
    overflow: 'hidden',
    isolation: 'isolate',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
  },
  order: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '5px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  root: {
    display: 'grid',
    gap: '9px',
  },
  srOnly: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    overflow: 'hidden',
    clip: 'rect(0 0 0 0)',
    whiteSpace: 'nowrap',
  },
})
