import * as stylex from '@stylexjs/stylex'
import { Button, IconButton, TextInput } from '@astryxdesign/core'
import { ChevronDown, ChevronRight, Plus, Search, X } from 'lucide-react'
import { useId, type ReactNode, type Ref } from 'react'

import type {
  ModelAliasEditorLabels,
  ModelDraftValue,
  ModelNameConflict,
} from '@shared/domain/models/model-draft'

import { LedgerRecordList, ledgerRecordStyles } from '@app/components/LedgerRecordList'
import { useT } from '../../app/i18n'

import { styles } from './model-alias-editor-styles'

export interface ModelAliasEditorHandle {
  addManual(): Promise<void>
  focusFirstInvalid(): Promise<void>
}
import { FieldError } from './ModelAliasFieldError'
import { useModelAliasEditorState } from './use-model-alias-editor'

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
  validationMode?: 'immediate' | 'blur'
  showAllErrors?: boolean
  extraColumn?: { label: string; render: (item: T, index: number) => ReactNode }
  splitRoutingColumns?: boolean
  renderReasoningColumn?: (item: T, index: number) => ReactNode
  removeColumnLabel?: string
  removeIcon?: ReactNode
  renderThirdColumn?: (item: T, index: number) => ReactNode
  renderRowActions?: (item: T, index: number) => ReactNode
  onChange(value: T[]): void
  onSearchChange?(value: string): void
  onVisibleValidationChange?(indexes: Set<number>): void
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
  validationMode = 'immediate',
  showAllErrors = false,
  extraColumn,
  splitRoutingColumns = false,
  renderReasoningColumn,
  removeColumnLabel,
  removeIcon,
  renderThirdColumn,
  renderRowActions,
  onChange,
  onSearchChange,
  onVisibleValidationChange,
  ref,
}: ModelAliasEditorProps<T>) {
  const t = useT()
  const instanceId = useId()
  const editor = useModelAliasEditorState({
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
  })
  const {
    rootRef,
    searchValue,
    setSearchValue,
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

  function renderPriority(item: T, index: number) {
    const error = visiblePriorityError(index)
    const id = `${instanceId}-model-priority-${index}`
    return (
      <span {...stylex.props(styles.routeField)}>
        <TextInput
          label={labels.priority}
          id={id}
          isLabelHidden
          size="sm"
          controlClassName={error === '' && !disabled ? 'group-model-inline-control' : undefined}
          controlXstyle={[styles.inputControl, error !== '' && styles.inputControlInvalid]}
          controlStyle={
            {
              '--font-family-body': 'var(--font-mono)',
              '--text-body-size': 'var(--text-meta)',
            } as React.CSSProperties
          }
          value={routeCountText(item, 'priority')}
          aria-label={labels.priority}
          status={error !== '' ? { type: 'error' } : undefined}
          hasSpellCheck={false}
          isDisabled={disabled}
          aria-describedby={error !== '' ? `${id}-error` : undefined}
          data-model-priority-index={String(index)}
          onChange={(value) => updateRouteCount(index, 'priority', value)}
          onBlur={() => releaseRouteText(item, 'priority')}
        />
        {error !== '' && <FieldError id={id} error={error} />}
      </span>
    )
  }

  return (
    <div ref={rootRef} {...stylex.props(styles.root)}>
      {searchable && (
        <div {...stylex.props(styles.toolbar)}>
          <label {...stylex.props(styles.search)}>
            <span>{labels.searchLabel}</span>
            <TextInput
              label={labels.search}
              isLabelHidden
              placeholder={labels.search}
              value={searchValue}
              isDisabled={disabled}
              hasClear
              size="sm"
              startIcon={<Search size={14} aria-hidden="true" />}
              onChange={setSearchValue}
            />
          </label>
          <span {...stylex.props(styles.count)} aria-live="polite">
            {labels.count(value.length)}
          </span>
        </div>
      )}

      <LedgerRecordList
        label={labels.tableLabel}
        scrollHint={t('groups.collection.scrollHint')}
        rowCount={visibleRowCount + groupHeaderCount + 1}
        grid={
          splitRoutingColumns
            ? 'minmax(140px, 20fr) minmax(140px, 18fr) minmax(105px, 13fr) minmax(100px, 12fr) 64px 64px minmax(126px, 16fr) minmax(180px, 28fr)'
            : extraColumn
              ? 'minmax(140px, 20fr) minmax(140px, 18fr) minmax(105px, 13fr) minmax(110px, 14fr) minmax(280px, 35fr) 40px'
              : 'minmax(160px, 22fr) minmax(180px, 26fr) minmax(110px, 14fr) minmax(280px, 38fr) 40px'
        }
        cardGrid="minmax(0, 0.7fr) minmax(0, 1.3fr)"
        recordMinHeight="58px"
        recordPadding="5px 0"
        columnGap="12px"
        header={
          visibleRowCount === 0 && hideEmptyHeader ? null : (
            <>
              <span role="columnheader" {...stylex.props(ledgerRecordStyles.cell)}>
                {labels.id}
              </span>
              <span role="columnheader" {...stylex.props(ledgerRecordStyles.cell)}>
                {labels.alias}
              </span>
              {extraColumn && (
                <span role="columnheader" {...stylex.props(ledgerRecordStyles.cell)}>
                  {extraColumn.label}
                </span>
              )}
              {splitRoutingColumns && (
                <>
                  <span role="columnheader" {...stylex.props(ledgerRecordStyles.cell)}>
                    {labels.reasoning ?? 'Reasoning policy'}
                  </span>
                  <span role="columnheader" {...stylex.props(ledgerRecordStyles.cell)}>
                    {labels.weight ?? 'Weight'}
                  </span>
                  <span role="columnheader" {...stylex.props(ledgerRecordStyles.cell)}>
                    {labels.priority ?? 'Priority'}
                  </span>
                </>
              )}
              {!splitRoutingColumns && (
                <span role="columnheader" {...stylex.props(ledgerRecordStyles.cell)}>
                  {labels.weight} / {labels.priority}
                </span>
              )}
              <span role="columnheader" {...stylex.props(ledgerRecordStyles.cell)}>
                {thirdColumnLabel ?? labels.thirdColumn}
              </span>
              {!hideActionsHeader && (
                <span
                  role="columnheader"
                  aria-label={removeColumnLabel ?? labels.actions}
                  {...stylex.props(ledgerRecordStyles.cell)}
                />
              )}
            </>
          )
        }
      >
        {renderList.map((render, renderIndex) =>
          render.kind === 'header' ? (
            <article
              key={render.key}
              {...stylex.props(ledgerRecordStyles.record)}
              role="row"
              aria-rowindex={renderIndex + 2}
            >
              <div {...stylex.props(ledgerRecordStyles.cell, styles.groupCell)} role="cell">
                <button
                  type="button"
                  {...stylex.props(styles.groupToggle)}
                  aria-expanded={!collapsedGroups.has(render.group.clientModel)}
                  disabled={disabled}
                  onClick={() => toggleGroup(render.group.clientModel)}
                >
                  {collapsedGroups.has(render.group.clientModel) ? (
                    <ChevronRight size={14} aria-hidden="true" />
                  ) : (
                    <ChevronDown size={14} aria-hidden="true" />
                  )}
                  <strong>{render.group.clientModel}</strong>
                  <span {...stylex.props(styles.groupCount)}>{render.group.rows.length}</span>
                </button>
              </div>
            </article>
          ) : (
            <article
              key={render.key}
              data-testid="model-alias-editor__record"
              {...stylex.props(
                ledgerRecordStyles.record,
                visibleInvalidIndexes.has(render.index) && styles.recordInvalid,
                render.nested && styles.recordNested,
              )}
              role="row"
              aria-rowindex={renderIndex + 2}
            >
              <div
                {...stylex.props(
                  ledgerRecordStyles.cell,
                  styles.idCell,
                  (render.item.weight ?? 1) === 0 && styles.disabledCell,
                )}
                role="cell"
              >
                <span {...stylex.props(styles.mobileLabel)}>{labels.id}</span>
                {(() => {
                  const idError = visibleModelIDError(render.item, render.index)
                  const idFieldId = `${instanceId}-model-id-${render.index}`
                  return (
                    <span {...stylex.props(styles.fieldWrap)}>
                      {render.item.editable_id ? (
                        <TextInput
                          label={labels.id}
                          id={idFieldId}
                          isLabelHidden
                          size="sm"
                          controlXstyle={[
                            styles.inputControl,
                            idError !== '' && styles.inputControlInvalid,
                          ]}
                          controlStyle={
                            {
                              '--font-family-body': 'var(--font-mono)',
                              '--text-body-size': 'var(--text-meta)',
                            } as React.CSSProperties
                          }
                          value={render.item.id}
                          aria-label={labels.id}
                          placeholder={labels.manualId}
                          status={idError !== '' ? { type: 'error' } : undefined}
                          hasSpellCheck={false}
                          isDisabled={disabled}
                          aria-describedby={idError !== '' ? `${idFieldId}-error` : undefined}
                          data-model-id-index={String(render.index)}
                          onChange={(value) => updateRow(render.index, { id: value })}
                          onBlur={() => touchModelID(render.item.key)}
                        />
                      ) : (
                        <code
                          {...stylex.props(styles.idCode)}
                          aria-describedby={idError !== '' ? `${idFieldId}-error` : undefined}
                        >
                          {render.item.id}
                        </code>
                      )}
                      {idError !== '' && <FieldError id={idFieldId} error={idError} />}
                    </span>
                  )
                })()}
              </div>

              <div
                {...stylex.props(
                  ledgerRecordStyles.cell,
                  styles.aliasCell,
                  (render.item.weight ?? 1) === 0 && styles.disabledCell,
                )}
                role="cell"
              >
                <span {...stylex.props(styles.mobileLabel)}>{labels.alias}</span>
                <div {...stylex.props(styles.aliasControl)}>
                  {(() => {
                    const aliasError = visibleModelAliasError(render.item, render.index)
                    const aliasFieldId = `${instanceId}-model-alias-${render.index}`
                    return (
                      <span {...stylex.props(styles.fieldWrap, styles.aliasField)}>
                        <TextInput
                          label={labels.aliasFor(render.item.id)}
                          id={aliasFieldId}
                          isLabelHidden
                          size="sm"
                          controlClassName={
                            aliasError === '' && !disabled
                              ? 'group-model-inline-control'
                              : undefined
                          }
                          controlXstyle={[
                            styles.inputControl,
                            aliasError !== '' && styles.inputControlInvalid,
                          ]}
                          controlStyle={
                            {
                              '--font-family-body': 'var(--font-mono)',
                              '--text-body-size': 'var(--text-meta)',
                            } as React.CSSProperties
                          }
                          value={render.item.alias}
                          aria-label={labels.aliasFor(render.item.id)}
                          placeholder={labels.aliasPlaceholder}
                          status={aliasError !== '' ? { type: 'error' } : undefined}
                          hasSpellCheck={false}
                          isDisabled={disabled}
                          aria-describedby={aliasError !== '' ? `${aliasFieldId}-error` : undefined}
                          data-alias-input-index={String(render.index)}
                          onChange={(value) => updateRow(render.index, { alias: value })}
                          onBlur={() => touchAlias(render.item.key)}
                        />
                        {aliasError !== '' && <FieldError id={aliasFieldId} error={aliasError} />}
                      </span>
                    )
                  })()}
                </div>
              </div>

              {extraColumn && (
                <div {...stylex.props(ledgerRecordStyles.cell, styles.extraColumn)} role="cell">
                  <span {...stylex.props(styles.mobileLabel)}>{extraColumn.label}</span>
                  {extraColumn.render(render.item, render.index)}
                </div>
              )}

              {splitRoutingColumns && (
                <div {...stylex.props(ledgerRecordStyles.cell, styles.thirdColumn)} role="cell">
                  <span {...stylex.props(styles.mobileLabel)}>
                    {labels.reasoning ?? 'Reasoning policy'}
                  </span>
                  {renderReasoningColumn?.(render.item, render.index)}
                </div>
              )}

              <div {...stylex.props(ledgerRecordStyles.cell, styles.routeCell)} role="cell">
                <span {...stylex.props(styles.mobileLabel)}>
                  {splitRoutingColumns ? labels.weight : `${labels.weight} / ${labels.priority}`}
                </span>
                <div
                  {...stylex.props(
                    styles.routeInputs,
                    splitRoutingColumns && styles.splitRouteInput,
                  )}
                >
                  {(() => {
                    const weightError = visibleWeightError(render.index)
                    const weightId = `${instanceId}-model-weight-${render.index}`
                    return (
                      <span {...stylex.props(styles.routeField)}>
                        <TextInput
                          label={labels.weight}
                          id={weightId}
                          size="sm"
                          isLabelHidden
                          controlClassName={
                            weightError === '' && !disabled
                              ? 'group-model-inline-control'
                              : undefined
                          }
                          controlXstyle={[
                            styles.inputControl,
                            weightError !== '' && styles.inputControlInvalid,
                          ]}
                          controlStyle={
                            {
                              '--font-family-body': 'var(--font-mono)',
                              '--text-body-size': 'var(--text-meta)',
                            } as React.CSSProperties
                          }
                          value={routeCountText(render.item, 'weight')}
                          aria-label={labels.weight}
                          status={weightError !== '' ? { type: 'error' } : undefined}
                          hasSpellCheck={false}
                          isDisabled={disabled}
                          aria-describedby={weightError !== '' ? `${weightId}-error` : undefined}
                          data-model-weight-index={String(render.index)}
                          onChange={(value) => updateRouteCount(render.index, 'weight', value)}
                          onBlur={() => releaseRouteText(render.item, 'weight')}
                        />
                        {weightError !== '' && <FieldError id={weightId} error={weightError} />}
                      </span>
                    )
                  })()}
                  {!splitRoutingColumns && renderPriority(render.item, render.index)}
                </div>
              </div>

              {splitRoutingColumns && (
                <div {...stylex.props(ledgerRecordStyles.cell, styles.routeCell)} role="cell">
                  <span {...stylex.props(styles.mobileLabel)}>{labels.priority}</span>
                  <div {...stylex.props(styles.routeInputs, styles.splitRouteInput)}>
                    {renderPriority(render.item, render.index)}
                  </div>
                </div>
              )}

              <div {...stylex.props(ledgerRecordStyles.cell, styles.thirdColumn)} role="cell">
                <span {...stylex.props(styles.mobileLabel)}>{labels.thirdColumn}</span>
                {renderThirdColumn?.(render.item, render.index)}
              </div>

              <div
                {...stylex.props(
                  ledgerRecordStyles.cell,
                  renderRowActions ? styles.expandedActions : styles.actions,
                )}
                role="cell"
              >
                {renderRowActions?.(render.item, render.index)}
                <IconButton
                  variant="ghost"
                  size="sm"
                  isDisabled={disabled}
                  label={labels.removeFor(render.item.id || labels.manualId)}
                  icon={removeIcon ?? <X size={16} aria-hidden="true" />}
                  onClick={() => removeRow(render.index)}
                />
              </div>
            </article>
          ),
        )}

        {visibleRowCount === 0 && (
          <article
            {...stylex.props(ledgerRecordStyles.record, styles.empty)}
            role="row"
            aria-rowindex={2}
          >
            <span {...stylex.props(ledgerRecordStyles.cell, styles.emptyCell)} role="cell">
              {value.length ? labels.noMatches : labels.empty}
            </span>
          </article>
        )}
      </LedgerRecordList>

      {addable && (
        <Button
          variant="ghost"
          size="sm"
          xstyle={styles.add}
          isDisabled={disabled || !createRow}
          icon={<Plus size={16} aria-hidden="true" />}
          label={labels.addInline}
          onClick={() => void addManual()}
        />
      )}
    </div>
  )
}
