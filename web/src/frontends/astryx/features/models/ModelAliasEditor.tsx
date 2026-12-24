import * as stylex from '@stylexjs/stylex'
import { Button, TextInput, Icon, Text } from '@astryxdesign/core'
import { Plus, Search } from 'lucide-react'
import { useId, type ReactNode, type Ref } from 'react'

import type {
  ModelAliasEditorLabels,
  ModelDraftValue,
  ModelNameConflict,
} from '@shared/domain/models/model-draft'

import { LedgerRecordList } from '@app/components/LedgerRecordList'
import { useT } from '../../app/i18n'

import { styles } from './model-alias-editor-styles'
import {
  AliasEditorEmptyRow,
  AliasEditorGroupRow,
  AliasEditorHeader,
  AliasEditorRecordRow,
} from './ModelAliasEditorParts'

export interface ModelAliasEditorHandle {
  addManual: () => Promise<void>
  focusFirstInvalid: () => Promise<void>
}
function aliasEditorGrid(extraColumn: boolean, splitRoutingColumns: boolean) {
  if (splitRoutingColumns) {
    return 'minmax(140px, 20fr) minmax(140px, 18fr) minmax(105px, 13fr) minmax(152px, 12fr) 64px 64px minmax(126px, 16fr) minmax(180px, 28fr)'
  }
  if (extraColumn) {
    return 'minmax(140px, 20fr) minmax(140px, 18fr) minmax(105px, 13fr) minmax(110px, 14fr) minmax(280px, 35fr) 40px'
  }
  return 'minmax(160px, 22fr) minmax(180px, 26fr) minmax(110px, 14fr) minmax(280px, 38fr) 40px'
}
import { useModelAliasEditorState, type ModelTouch } from './use-model-alias-editor'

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
    <Text as="div" type="inherit" display="block" ref={rootRef} xstyle={styles.root}>
      {searchable && (
        <Text as="div" type="inherit" display="block" xstyle={styles.toolbar}>
          <label {...stylex.props(styles.search)}>
            <Text as="span" type="inherit">{labels.searchLabel}</Text>
            <TextInput
              label={labels.search}
              isLabelHidden
              placeholder={labels.search}
              value={searchValue}
              isDisabled={disabled}
              hasClear
              size="sm"
              startIcon={<Icon icon={Search} size="sm" />}
              onChange={updateSearch}
            />
          </label>
          <Text as="span" type="inherit" xstyle={styles.count} aria-live="polite">
            {labels.count(value.length)}
          </Text>
        </Text>
      )}

      <LedgerRecordList
        label={labels.tableLabel}
        scrollHint={t('groups.collection.scrollHint')}
        rowCount={visibleRowCount + groupHeaderCount + 1}
        grid={aliasEditorGrid(Boolean(extraColumn), splitRoutingColumns)}
        cardGrid="minmax(0, 0.7fr) minmax(0, 1.3fr)"
        recordMinHeight={splitRoutingColumns ? '66px' : '58px'}
        recordPadding="5px 0"
        columnGap="12px"
        headerXstyle={splitRoutingColumns ? styles.headerSplit : undefined}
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
        <Button
          variant="ghost"
          size="sm"
          xstyle={styles.add}
          isDisabled={disabled || !createRow}
          icon={<Icon icon={Plus} size="sm" />}
          label={labels.addInline}
          onClick={() => void addManual()}
        />
      )}
    </Text>
  )
}
