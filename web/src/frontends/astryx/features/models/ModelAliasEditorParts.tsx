import type { CSSProperties, ReactNode } from 'react'

import * as stylex from '@stylexjs/stylex'

import { IconButton, TextInput } from '@astryxdesign/core'
import { ChevronDown, ChevronRight, X } from 'lucide-react'

import { ledgerRecordStyles } from '../../components/ledger-record.styles'

import { FieldError } from './ModelAliasFieldError'
import type {
  ModelAliasEditorLabels,
  ModelDraftKey,
  ModelDraftValue,
} from '@shared/domain/models/model-draft'

import { styles } from './model-alias-editor-styles'

export interface AliasEditorColumnRender<T> {
  label: string
  render: (item: T, index: number) => ReactNode
}

export type AliasEditorRenderState<T> =
  | {
      kind: 'header'
      key: string
      group: {
        clientModel: string
        rows: readonly { item: T; index: number }[]
      }
    }
  | {
      kind: 'row'
      key: string | number
      item: T
      index: number
      nested: boolean
    }

interface AliasEditorRowProps<T extends ModelDraftValue> {
  render: Extract<AliasEditorRenderState<T>, { kind: 'row' }>
  renderIndex: number
  disabled: boolean
  labels: ModelAliasEditorLabels
  instanceId: string
  extraColumn?: AliasEditorColumnRender<T>
  splitRoutingColumns: boolean
  renderReasoningColumn?: (item: T, index: number) => ReactNode
  removeColumnLabel?: string
  removeIcon?: ReactNode
  renderThirdColumn?: (item: T, index: number) => ReactNode
  renderRowActions?: (item: T, index: number) => ReactNode
  invalid: boolean
  visibleModelIDError: (item: T, index: number) => string
  visibleModelAliasError: (item: T, index: number) => string
  visibleWeightError: (index: number) => string
  visiblePriorityError: (index: number) => string
  routeCountText: (item: T, field: 'weight' | 'priority') => string
  updateRow: (
    index: number,
    patch: Partial<Pick<ModelDraftValue, 'id' | 'alias' | 'alias_enabled' | 'weight' | 'priority'>>,
  ) => void
  updateRouteCount: (index: number, field: 'weight' | 'priority', value: string) => void
  releaseRouteText: (item: T, field: 'weight' | 'priority') => void
  touchModelID: (key: ModelDraftKey) => void
  touchAlias: (key: ModelDraftKey) => void
  removeRow: (index: number) => void
}

function inputControlStyle(invalid: boolean, disabled: boolean) {
  return {
    controlClassName: !invalid && !disabled ? 'group-model-inline-control' : undefined,
    controlXstyle: [styles.inputControl, invalid && styles.inputControlInvalid],
    controlStyle: {
      '--font-family-body': 'var(--font-mono)',
      '--text-body-size': 'var(--text-meta)',
    } as CSSProperties,
  }
}

function renderPriority<T extends ModelDraftValue>(
  props: Pick<
    AliasEditorRowProps<T>,
    | 'labels'
    | 'instanceId'
    | 'disabled'
    | 'visiblePriorityError'
    | 'routeCountText'
    | 'updateRouteCount'
    | 'releaseRouteText'
  >,
  item: T,
  index: number,
) {
  const error = props.visiblePriorityError(index)
  const id = `${props.instanceId}-model-priority-${index}`
  return (
    <span {...stylex.props(styles.routeField)}>
      <TextInput
        label={props.labels.priority}
        id={id}
        isLabelHidden
        size="sm"
        {...inputControlStyle(error !== '', props.disabled)}
        value={props.routeCountText(item, 'priority')}
        aria-label={props.labels.priority}
        status={error !== '' ? { type: 'error' } : undefined}
        hasSpellCheck={false}
        isDisabled={props.disabled}
        aria-describedby={error !== '' ? `${id}-error` : undefined}
        data-model-priority-index={String(index)}
        onChange={(value) => props.updateRouteCount(index, 'priority', value)}
        onBlur={() => props.releaseRouteText(item, 'priority')}
      />
      {error !== '' && <FieldError id={id} error={error} />}
    </span>
  )
}

export function AliasEditorGroupRow<T extends ModelDraftValue>({
  render,
  renderIndex,
  disabled,
  collapsedGroups,
  toggleGroup,
}: {
  render: Extract<AliasEditorRenderState<T>, { kind: 'header' }>
  renderIndex: number
  disabled: boolean
  collapsedGroups: ReadonlySet<string>
  toggleGroup: (clientModel: string) => void
}) {
  return (
    <div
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
    </div>
  )
}

function AliasEditorIdCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, visibleModelIDError } = props
  const error = visibleModelIDError(render.item, render.index)
  const fieldId = `${instanceId}-model-id-${render.index}`
  return (
    <div
      {...stylex.props(
        ledgerRecordStyles.cell,
        styles.idCell,
        (render.item.weight ?? 1) === 0 && styles.disabledCell,
      )}
      role="cell"
    >
      <span {...stylex.props(styles.mobileLabel)}>{labels.id}</span>
      <span {...stylex.props(styles.fieldWrap)}>
        {render.item.editable_id ? (
          <TextInput
            label={labels.id}
            id={fieldId}
            isLabelHidden
            size="sm"
            controlXstyle={[styles.inputControl, error !== '' && styles.inputControlInvalid]}
            controlStyle={
              {
                '--font-family-body': 'var(--font-mono)',
                '--text-body-size': 'var(--text-meta)',
              } as CSSProperties
            }
            value={render.item.id}
            aria-label={labels.id}
            placeholder={labels.manualId}
            status={error !== '' ? { type: 'error' } : undefined}
            hasSpellCheck={false}
            isDisabled={disabled}
            aria-describedby={error !== '' ? `${fieldId}-error` : undefined}
            data-model-id-index={String(render.index)}
            onChange={(value) => props.updateRow(render.index, { id: value })}
            onBlur={() => props.touchModelID(render.item.key)}
          />
        ) : (
          <code
            {...stylex.props(styles.idCode)}
            aria-describedby={error !== '' ? `${fieldId}-error` : undefined}
          >
            {render.item.id}
          </code>
        )}
        {error !== '' && <FieldError id={fieldId} error={error} />}
      </span>
    </div>
  )
}

function AliasEditorAliasCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, visibleModelAliasError } = props
  const error = visibleModelAliasError(render.item, render.index)
  const fieldId = `${instanceId}-model-alias-${render.index}`
  return (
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
        <span {...stylex.props(styles.fieldWrap, styles.aliasField)}>
          <TextInput
            label={labels.aliasFor(render.item.id)}
            id={fieldId}
            isLabelHidden
            size="sm"
            {...inputControlStyle(error !== '', disabled)}
            value={render.item.alias}
            aria-label={labels.aliasFor(render.item.id)}
            placeholder={labels.aliasPlaceholder}
            status={error !== '' ? { type: 'error' } : undefined}
            hasSpellCheck={false}
            isDisabled={disabled}
            aria-describedby={error !== '' ? `${fieldId}-error` : undefined}
            data-alias-input-index={String(render.index)}
            onChange={(value) => props.updateRow(render.index, { alias: value })}
            onBlur={() => props.touchAlias(render.item.key)}
          />
          {error !== '' && <FieldError id={fieldId} error={error} />}
        </span>
      </div>
    </div>
  )
}

function AliasEditorWeightCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, splitRoutingColumns, visibleWeightError } = props
  const error = visibleWeightError(render.index)
  const fieldId = `${instanceId}-model-weight-${render.index}`
  return (
    <div {...stylex.props(ledgerRecordStyles.cell, styles.routeCell)} role="cell">
      <span {...stylex.props(styles.mobileLabel)}>
        {splitRoutingColumns ? labels.weight : `${labels.weight} / ${labels.priority}`}
      </span>
      <div {...stylex.props(styles.routeInputs, splitRoutingColumns && styles.splitRouteInput)}>
        <span {...stylex.props(styles.routeField)}>
          <TextInput
            label={labels.weight}
            id={fieldId}
            size="sm"
            isLabelHidden
            {...inputControlStyle(error !== '', disabled)}
            value={props.routeCountText(render.item, 'weight')}
            aria-label={labels.weight}
            status={error !== '' ? { type: 'error' } : undefined}
            hasSpellCheck={false}
            isDisabled={disabled}
            aria-describedby={error !== '' ? `${fieldId}-error` : undefined}
            data-model-weight-index={String(render.index)}
            onChange={(value) => props.updateRouteCount(render.index, 'weight', value)}
            onBlur={() => props.releaseRouteText(render.item, 'weight')}
          />
          {error !== '' && <FieldError id={fieldId} error={error} />}
        </span>
        {!splitRoutingColumns && renderPriority(props, render.item, render.index)}
      </div>
    </div>
  )
}

function AliasEditorActionsCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, removeIcon, renderRowActions } = props
  return (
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
        onClick={() => props.removeRow(render.index)}
      />
    </div>
  )
}

export function AliasEditorRecordRow<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, renderIndex, invalid, labels, extraColumn, splitRoutingColumns } = props
  return (
    <div
      key={render.key}
      data-testid="model-alias-editor__record"
      {...stylex.props(
        ledgerRecordStyles.record,
        invalid && styles.recordInvalid,
        render.nested && styles.recordNested,
      )}
      role="row"
      aria-rowindex={renderIndex + 2}
    >
      <AliasEditorIdCell {...props} />
      <AliasEditorAliasCell {...props} />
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
          {props.renderReasoningColumn?.(render.item, render.index)}
        </div>
      )}
      <AliasEditorWeightCell {...props} />
      {splitRoutingColumns && (
        <div {...stylex.props(ledgerRecordStyles.cell, styles.routeCell)} role="cell">
          <span {...stylex.props(styles.mobileLabel)}>{labels.priority}</span>
          <div {...stylex.props(styles.routeInputs, styles.splitRouteInput)}>
            {renderPriority(props, render.item, render.index)}
          </div>
        </div>
      )}
      <div {...stylex.props(ledgerRecordStyles.cell, styles.thirdColumn)} role="cell">
        <span {...stylex.props(styles.mobileLabel)}>{labels.thirdColumn}</span>
        {props.renderThirdColumn?.(render.item, render.index)}
      </div>
      <AliasEditorActionsCell {...props} />
    </div>
  )
}

export function AliasEditorEmptyRow({ label }: { label: string }) {
  return (
    <div {...stylex.props(ledgerRecordStyles.record, styles.empty)} role="row" aria-rowindex={2}>
      <span {...stylex.props(ledgerRecordStyles.cell, styles.emptyCell)} role="cell">
        {label}
      </span>
    </div>
  )
}

export function AliasEditorHeader<T extends ModelDraftValue>({
  labels,
  visibleRowCount,
  hideEmptyHeader,
  hideActionsHeader,
  thirdColumnLabel,
  extraColumn,
  splitRoutingColumns,
  removeColumnLabel,
}: {
  labels: ModelAliasEditorLabels
  visibleRowCount: number
  hideEmptyHeader: boolean
  hideActionsHeader: boolean
  thirdColumnLabel?: string
  extraColumn?: AliasEditorColumnRender<T>
  splitRoutingColumns: boolean
  removeColumnLabel?: string
}) {
  if (visibleRowCount === 0 && hideEmptyHeader) return null
  return (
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
