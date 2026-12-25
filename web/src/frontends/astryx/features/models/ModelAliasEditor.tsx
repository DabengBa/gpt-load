import { Button, HStack, Icon, Text, TextInput, VStack } from '@astryxdesign/core'
import { Plus, Search } from 'lucide-react'
import { useId, type ReactNode, type Ref } from 'react'

import type {
  ModelAliasEditorLabels,
  ModelDraftValue,
  ModelNameConflict,
} from '@shared/domain/models/model-draft'

import { LedgerRecordList } from '@app/components/LedgerRecordList'
import { useT } from '../../app/i18n'

import {
  AliasEditorEmptyRow,
  AliasEditorGroupRow,
  AliasEditorHeader,
  AliasEditorRecordRow,
} from './ModelAliasEditorParts'
import { useModelAliasEditorState, type ModelTouch } from './use-model-alias-editor'

export interface ModelAliasEditorHandle {
  addManual: () => Promise<void>
  focusFirstInvalid: () => Promise<void>
}

export interface ModelAliasEditorProps<T extends ModelDraftValue> {
  value: T[]
  conflicts: readonly ModelNameConflict[]
  labels: ModelAliasEditorLabels
  createRow?: () => T
  disabled?: boolean
  searchable?: boolean
  addable?: boolean
  hideEmptyHeader?: boolean
  hideActionsHeader?: boolean
  thirdColumnLabel?: string
  search?: string
  extraColumn?: { label: string; render: (item: T, index: number) => ReactNode }
  splitRoutingColumns?: boolean
  renderReasoningColumn?: (item: T, index: number) => ReactNode
  removeColumnLabel?: string
  removeIcon?: ReactNode
  renderThirdColumn?: (item: T, index: number) => ReactNode
  renderRowActions?: (item: T, index: number) => ReactNode
  onChange: (value: T[]) => void
  onSearchChange?: (value: string) => void
  modelTouch?: ModelTouch
  ref?: Ref<ModelAliasEditorHandle>
}

export function ModelAliasEditor<T extends ModelDraftValue>({
  value,
  conflicts,
  labels,
  createRow,
  disabled = false,
  searchable = true,
  addable = true,
  hideEmptyHeader = false,
  hideActionsHeader = false,
  thirdColumnLabel,
  search,
  extraColumn,
  splitRoutingColumns = false,
  renderReasoningColumn,
  removeColumnLabel,
  removeIcon,
  renderThirdColumn,
  renderRowActions,
  onChange,
  onSearchChange,
  modelTouch,
  ref,
}: ModelAliasEditorProps<T>) {
  const t = useT()
  const instanceId = useId()
  const columnCount = 5 + Number(Boolean(extraColumn)) + (splitRoutingColumns ? 2 : 0)
  const editor = useModelAliasEditorState({
    value,
    conflicts,
    labels,
    createRow,
    disabled,
    search,
    onChange,
    onSearchChange,
    modelTouch,
    ref,
  })
  const {
    rootRef,
    searchValue,
    setSearchValue: updateInternalSearch,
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
  } = editor

  function updateSearch(next: string): void {
    updateInternalSearch(next)
  }

  return (
    <VStack ref={rootRef} gap={3}>
      {searchable && (
        <HStack wrap="wrap" align="center" justify="between" gap={2}>
          <TextInput
            label={labels.searchLabel}
            isLabelHidden
            placeholder={labels.search}
            value={searchValue}
            isDisabled={disabled}
            hasClear
            size="sm"
            startIcon={<Icon icon={Search} size="sm" />}
            onChange={updateSearch}
          />
          <Text type="supporting" color="secondary" aria-live="polite">
            {labels.count(value.length)}
          </Text>
        </HStack>
      )}

      <LedgerRecordList
        label={labels.tableLabel}
        scrollHint={t('groups.collection.scrollHint')}
        rowCount={visibleRowCount + groupHeaderCount + 1}
        header={
          <AliasEditorHeader
            labels={labels}
            visibleRowCount={visibleRowCount}
            hideEmptyHeader={hideEmptyHeader}
            hideActionsHeader={hideActionsHeader}
            thirdColumnLabel={thirdColumnLabel}
            extraColumn={extraColumn}
            splitRoutingColumns={splitRoutingColumns}
            removeColumnLabel={removeColumnLabel}
          />
        }
      >
        {renderList.map((render, renderIndex) =>
          render.kind === 'header' ? (
            <AliasEditorGroupRow
              columnCount={columnCount}
              key={render.key}
              render={render}
              renderIndex={renderIndex}
              disabled={disabled}
              collapsedGroups={collapsedGroups}
              toggleGroup={toggleGroup}
            />
          ) : (
            <AliasEditorRecordRow
              key={render.key}
              render={render}
              renderIndex={renderIndex}
              disabled={disabled}
              labels={labels}
              instanceId={instanceId}
              extraColumn={extraColumn}
              splitRoutingColumns={splitRoutingColumns}
              renderReasoningColumn={renderReasoningColumn}
              removeIcon={removeIcon}
              renderThirdColumn={renderThirdColumn}
              renderRowActions={renderRowActions}
              invalid={visibleInvalidIndexes.has(render.index)}
              visibleModelIDError={visibleModelIDError}
              visibleModelAliasError={visibleModelAliasError}
              visibleWeightError={visibleWeightError}
              visiblePriorityError={visiblePriorityError}
              routeCountText={routeCountText}
              updateRow={updateRow}
              updateRouteCount={updateRouteCount}
              releaseRouteText={releaseRouteText}
              touchModelID={touchModelID}
              touchAlias={touchAlias}
              removeRow={removeRow}
            />
          ),
        )}

        {visibleRowCount === 0 && (
          <AliasEditorEmptyRow
            columnCount={columnCount}
            label={value.length ? labels.noMatches : labels.empty}
          />
        )}
      </LedgerRecordList>

      {addable && (
        <HStack justify="start">
          <Button
            variant="ghost"
            size="sm"
            isDisabled={disabled || !createRow}
            icon={<Icon icon={Plus} size="sm" />}
            label={labels.addInline}
            onClick={() => void addManual()}
          />
        </HStack>
      )}
    </VStack>
  )
}
