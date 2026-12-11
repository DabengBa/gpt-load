import { useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react'

import {
  modelDraftValidity,
  type ModelAliasEditorLabels,
  type ModelDraftKey,
  type ModelDraftValue,
  type ModelNameConflict,
} from '@shared/domain/models/model-draft'

import { buildRenderList, groupVisibleRows } from './model-alias-editor-groups'
import type { ModelAliasEditorHandle } from './ModelAliasEditor'

type RouteCountField = 'weight' | 'priority'

interface ModelAliasEditorStateInput<T extends ModelDraftValue> {
  value: T[]
  conflicts: readonly ModelNameConflict[]
  labels: ModelAliasEditorLabels
  createRow?: () => T
  disabled: boolean
  search?: string
  validationMode: 'immediate' | 'blur'
  showAllErrors: boolean
  onChange(value: T[]): void
  onSearchChange?(value: string): void
  onVisibleValidationChange?(indexes: Set<number>): void
  ref?: Ref<ModelAliasEditorHandle>
}

function sameIndexSet(a: Set<number>, b: Set<number>): boolean {
  if (a.size !== b.size) return false
  for (const value of a) if (!b.has(value)) return false
  return true
}

export function useModelAliasEditorState<T extends ModelDraftValue>({
  value,
  conflicts,
  labels,
  createRow,
  disabled,
  search,
  validationMode,
  showAllErrors,
  onChange,
  onSearchChange,
  onVisibleValidationChange,
  ref,
}: ModelAliasEditorStateInput<T>) {
  const rootRef = useRef<HTMLDivElement>(null)
  const [internalSearch, setInternalSearch] = useState(search ?? '')
  const [touchedModelIDs, setTouchedModelIDs] = useState<ReadonlySet<ModelDraftKey>>(new Set())
  const [touchedAliases, setTouchedAliases] = useState<ReadonlySet<ModelDraftKey>>(new Set())

  // Classic watch(props.search): external search value mirrors into the
  // internal draft (render adjustment — the change must not paint stale).
  const [lastSearch, setLastSearch] = useState(search)
  if (lastSearch !== search) {
    setLastSearch(search)
    setInternalSearch(search ?? '')
  }

  const searchValue = internalSearch
  function setSearchValue(next: string): void {
    setInternalSearch(next)
    onSearchChange?.(next)
  }

  const validity = modelDraftValidity(value, conflicts)
  const visibleGroups = groupVisibleRows(value, searchValue)
  const visibleRowCount = visibleGroups.reduce((total, group) => total + group.rows.length, 0)
  const groupHeaderCount = visibleGroups.filter((group) => group.rows.length > 1).length

  const [collapsedGroups, setCollapsedGroups] = useState<ReadonlySet<string>>(new Set())
  function toggleGroup(name: string): void {
    const next = new Set(collapsedGroups)
    if (next.has(name)) next.delete(name)
    else next.add(name)
    setCollapsedGroups(next)
  }

  const renderList = buildRenderList(visibleGroups, collapsedGroups)

  // In-progress text per route field. An untouched field states its effective
  // value (unset weight/priority route as 1) without writing 1 into the draft,
  // so persistence keeps null.
  const [routeText, setRouteText] = useState<Readonly<Record<string, string>>>({})

  function routeTextKey(key: ModelDraftKey, field: RouteCountField): string {
    return `${String(key)}:${field}`
  }

  function routeCountText(item: T, field: RouteCountField): string {
    const raw = routeText[routeTextKey(item.key, field)]
    return raw ?? String(item[field] ?? 1)
  }

  function updateRow(
    index: number,
    patch: Partial<Pick<ModelDraftValue, 'id' | 'alias' | 'alias_enabled' | RouteCountField>>,
  ): void {
    onChange(
      value.map((item, current) =>
        current === index
          ? ({
              ...item,
              ...patch,
              alias_enabled:
                patch.alias === undefined ? item.alias_enabled : patch.alias.trim() !== '',
            } as T)
          : ({ ...item, sources: [...item.sources] } as T),
      ),
    )
  }

  function updateRouteCount(index: number, field: RouteCountField, raw: string): void {
    setRouteText((previous) => ({
      ...previous,
      [routeTextKey(value[index].key, field)]: raw,
    }))
    const trimmed = raw.trim()
    if (trimmed === '') {
      updateRow(index, { [field]: null })
      return
    }
    updateRow(index, { [field]: Number(trimmed) })
  }

  function releaseRouteText(item: T, field: RouteCountField): void {
    const key = routeTextKey(item.key, field)
    setRouteText((previous) => {
      if (!(key in previous)) return previous
      const next = { ...previous }
      delete next[key]
      return next
    })
  }

  function removeRow(index: number): void {
    onChange(
      value
        .filter((_, current) => current !== index)
        .map((item) => ({ ...item, sources: [...item.sources] }) as T),
    )
  }

  function conflictMessage(index: number): string {
    const conflict = conflicts.find((item) => item.indexes.includes(index))
    return conflict ? labels.nameConflict(conflict.client_model) : ''
  }

  function modelIDError(item: ModelDraftValue, index: number): string {
    if (validity.emptyIDIndexes.has(index)) return labels.manualIdRequired
    if (!item.alias.trim() && validity.conflictIndexes.has(index)) {
      return conflictMessage(index)
    }
    return ''
  }

  function modelAliasError(item: ModelDraftValue, index: number): string {
    if (!item.alias.trim()) return ''
    return validity.conflictIndexes.has(index) ? conflictMessage(index) : ''
  }

  function visibleWeightError(index: number): string {
    if (validity.invalidWeightIndexes.has(index)) return labels.invalidWeight
    if (validity.zeroShareIndexes.has(index)) return labels.zeroShare
    return ''
  }

  function visiblePriorityError(index: number): string {
    return validity.invalidPriorityIndexes.has(index) ? labels.invalidPriority : ''
  }

  function visibleModelIDError(item: ModelDraftValue, index: number): string {
    const error = modelIDError(item, index)
    if (!error) return ''
    if (
      validationMode === 'immediate' ||
      showAllErrors ||
      !item.editable_id ||
      touchedModelIDs.has(item.key)
    ) {
      return error
    }
    return ''
  }

  function visibleModelAliasError(item: ModelDraftValue, index: number): string {
    const error = modelAliasError(item, index)
    if (!error) return ''
    if (validationMode === 'immediate' || showAllErrors || touchedAliases.has(item.key)) {
      return error
    }
    return ''
  }

  const visibleInvalidIndexes = new Set(
    value.flatMap((item, index) =>
      visibleModelIDError(item, index) ||
      visibleModelAliasError(item, index) ||
      visibleWeightError(index) ||
      visiblePriorityError(index)
        ? [index]
        : [],
    ),
  )

  // Classic watch(visibleInvalidIndexes, {immediate}) → emit only when the
  // set actually changes (content equality, not identity).
  const emittedInvalidRef = useRef<Set<number>>(new Set())
  useEffect(() => {
    if (sameIndexSet(emittedInvalidRef.current, visibleInvalidIndexes)) return
    emittedInvalidRef.current = new Set(visibleInvalidIndexes)
    onVisibleValidationChange?.(new Set(visibleInvalidIndexes))
  })

  function touchModelID(key: ModelDraftKey): void {
    if (touchedModelIDs.has(key)) return
    setTouchedModelIDs(new Set(touchedModelIDs).add(key))
  }

  function touchAlias(key: ModelDraftKey): void {
    if (touchedAliases.has(key)) return
    setTouchedAliases(new Set(touchedAliases).add(key))
  }

  async function addManual(): Promise<void> {
    if (disabled || !createRow) return
    setSearchValue('')
    const index = value.length
    onChange([...value.map((item) => ({ ...item, sources: [...item.sources] }) as T), createRow()])
    requestAnimationFrame(() => {
      rootRef.current?.querySelector<HTMLInputElement>(`[data-model-id-index="${index}"]`)?.focus()
    })
  }

  async function focusFirstInvalid(): Promise<void> {
    const index = Math.min(...validity.invalidIndexes)
    if (!Number.isFinite(index)) return
    setSearchValue('')
    const item = value[index]
    const targetsModelID =
      validity.emptyIDIndexes.has(index) ||
      (validity.conflictIndexes.has(index) && item?.editable_id && !item.alias.trim())
    const targetsWeight =
      validity.invalidWeightIndexes.has(index) || validity.zeroShareIndexes.has(index)
    const targetsPriority = validity.invalidPriorityIndexes.has(index)
    if (item) {
      if (targetsModelID) touchModelID(item.key)
      else if (item.alias.trim() && !targetsWeight && !targetsPriority) touchAlias(item.key)
    }
    await Promise.resolve()
    requestAnimationFrame(() => {
      const selector = targetsModelID
        ? `[data-model-id-index="${index}"]`
        : targetsWeight
          ? `[data-model-weight-index="${index}"]`
          : targetsPriority
            ? `[data-model-priority-index="${index}"]`
            : `[data-alias-input-index="${index}"]`
      rootRef.current?.querySelector<HTMLElement>(selector)?.focus()
    })
  }

  useImperativeHandle(ref, () => ({ addManual, focusFirstInvalid }))

  return {
    rootRef,
    searchValue,
    setSearchValue,
    visibleGroups,
    visibleRowCount,
    groupHeaderCount,
    collapsedGroups,
    toggleGroup,
    renderList,
    routeCountText,
    updateRow,
    updateRouteCount,
    releaseRouteText,
    removeRow,
    visibleModelIDError,
    visibleModelAliasError,
    visibleWeightError,
    visiblePriorityError,
    visibleInvalidIndexes,
    touchModelID,
    touchAlias,
    addManual,
  }
}
