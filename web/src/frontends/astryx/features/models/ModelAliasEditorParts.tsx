import type { CSSProperties, ReactNode } from 'react'

import * as stylex from '@stylexjs/stylex'

import { Button, IconButton, TextInput, Icon } from '@astryxdesign/core'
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

function inputControlStyle(
  invalid: boolean,
  disabled: boolean,
  inlineTreatment: boolean,
  numeric = false,
) {
  return {
    controlXstyle: [
      styles.inputControl,
      inlineTreatment && !invalid && !disabled && styles.inputControlInline,
      numeric && styles.inputControlNumeric,
      invalid && styles.inputControlInvalid,
    ],
    controlStyle: {
      '--font-family-body': 'var(--font-mono)',
      '--text-body-size': 'var(--text-meta)',
      ...(inlineTreatment && !invalid && !disabled
        ? { '--color-background-surface': 'transparent' }
        : {}),
    } as CSSProperties,
  }
}

function renderPriority<T extends ModelDraftValue>(
  props: Pick<
    AliasEditorRowProps<T>,
    | 'labels'
    | 'instanceId'
    | 'disabled'
    | 'splitRoutingColumns'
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
    <span {...stylex.props(styles.routeField, props.splitRoutingColumns && styles.routeFieldSplit)}>
      <TextInput
        label={props.labels.priority}
        id={id}
        isLabelHidden
        size="sm"
        {...inputControlStyle(error !== '', props.disabled, props.splitRoutingColumns, true)}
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
  columnCount,
  disabled,
  collapsedGroups,
  toggleGroup,
}: {
  render: Extract<AliasEditorRenderState<T>, { kind: 'header' }>
  renderIndex: number
  columnCount: number
  disabled: boolean
  collapsedGroups: ReadonlySet<string>
  toggleGroup: (clientModel: string) => void
}) {
  return (
    <tr
      key={render.key}
      {...stylex.props(ledgerRecordStyles.record)}
      aria-rowindex={renderIndex + 2}
    >
      <td colSpan={columnCount} {...stylex.props(ledgerRecordStyles.cell, styles.groupCell)}>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          label={render.group.clientModel}
          xstyle={styles.groupToggle}
          aria-expanded={!collapsedGroups.has(render.group.clientModel)}
          isDisabled={disabled}
          icon={
            <Icon
              icon={collapsedGroups.has(render.group.clientModel) ? ChevronRight : ChevronDown}
              size="sm"
            />
          }
          endContent={<span {...stylex.props(styles.groupCount)}>{render.group.rows.length}</span>}
          onClick={() => toggleGroup(render.group.clientModel)}
        />
      </td>
    </tr>
  )
}

function AliasEditorIdCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, visibleModelIDError } = props
  const error = visibleModelIDError(render.item, render.index)
  const fieldId = `${instanceId}-model-id-${render.index}`
  return (
    <td
      {...stylex.props(
        ledgerRecordStyles.cell,
        styles.idCell,
        (render.item.weight ?? 1) === 0 && styles.disabledCell,
      )}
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
            {...stylex.props(styles.idCode, props.splitRoutingColumns && styles.idCodeSplit)}
            aria-describedby={error !== '' ? `${fieldId}-error` : undefined}
          >
            {render.item.id}
          </code>
        )}
        {error !== '' && <FieldError id={fieldId} error={error} />}
      </span>
    </td>
  )
}

function AliasEditorAliasCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, visibleModelAliasError } = props
  const error = visibleModelAliasError(render.item, render.index)
  const fieldId = `${instanceId}-model-alias-${render.index}`
  return (
    <td
      {...stylex.props(
        ledgerRecordStyles.cell,
        styles.aliasCell,
        (render.item.weight ?? 1) === 0 && styles.disabledCell,
      )}
    >
      <span {...stylex.props(styles.mobileLabel)}>{labels.alias}</span>
      <div {...stylex.props(styles.aliasControl)}>
        <span {...stylex.props(styles.fieldWrap, styles.aliasField)}>
          <TextInput
            label={labels.aliasFor(render.item.id)}
            id={fieldId}
            isLabelHidden
            size="sm"
            {...inputControlStyle(error !== '', disabled, props.splitRoutingColumns)}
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
    </td>
  )
}

function AliasEditorWeightCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, splitRoutingColumns, visibleWeightError } = props
  const error = visibleWeightError(render.index)
  const fieldId = `${instanceId}-model-weight-${render.index}`
  return (
    <td {...stylex.props(ledgerRecordStyles.cell, styles.routeCell)}>
      <span {...stylex.props(styles.mobileLabel)}>
        {splitRoutingColumns ? labels.weight : `${labels.weight} / ${labels.priority}`}
      </span>
      <div {...stylex.props(styles.routeInputs, splitRoutingColumns && styles.splitRouteInput)}>
        <span {...stylex.props(styles.routeField, splitRoutingColumns && styles.routeFieldSplit)}>
          <TextInput
            label={labels.weight}
            id={fieldId}
            size="sm"
            isLabelHidden
            {...inputControlStyle(error !== '', disabled, splitRoutingColumns, true)}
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
    </td>
  )
}

function AliasEditorActionsCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, removeIcon, renderRowActions } = props
  return (
    <td
      {...stylex.props(
        ledgerRecordStyles.cell,
        renderRowActions ? styles.expandedActions : styles.actions,
      )}
    >
      {renderRowActions?.(render.item, render.index)}
      <IconButton
        variant="ghost"
        size="sm"
        xstyle={props.splitRoutingColumns ? styles.removeButtonSplit : undefined}
        isDisabled={disabled}
        label={labels.removeFor(render.item.id || labels.manualId)}
        icon={removeIcon ?? <Icon icon={X} size="sm" />}
        onClick={() => props.removeRow(render.index)}
      />
    </td>
  )
}

export function AliasEditorRecordRow<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, renderIndex, invalid, labels, extraColumn, splitRoutingColumns } = props
  return (
    <tr
      key={render.key}
      data-testid="model-alias-editor__record"
      {...stylex.props(
        ledgerRecordStyles.record,
        splitRoutingColumns && renderIndex === 0 && styles.recordFirstSplit,
        invalid && styles.recordInvalid,
        render.nested && styles.recordNested,
      )}
      aria-rowindex={renderIndex + 2}
    >
      <AliasEditorIdCell {...props} />
      <AliasEditorAliasCell {...props} />
      {extraColumn && (
        <td {...stylex.props(ledgerRecordStyles.cell, styles.extraColumn)}>
          <span {...stylex.props(styles.mobileLabel)}>{extraColumn.label}</span>
          {extraColumn.render(render.item, render.index)}
        </td>
      )}
      {splitRoutingColumns && (
        <td {...stylex.props(ledgerRecordStyles.cell, styles.thirdColumn)}>
          <span {...stylex.props(styles.mobileLabel)}>
            {labels.reasoning ?? 'Reasoning policy'}
          </span>
          {props.renderReasoningColumn?.(render.item, render.index)}
        </td>
      )}
      <AliasEditorWeightCell {...props} />
      {splitRoutingColumns && (
        <td {...stylex.props(ledgerRecordStyles.cell, styles.routeCell)}>
          <span {...stylex.props(styles.mobileLabel)}>{labels.priority}</span>
          <div {...stylex.props(styles.routeInputs, styles.splitRouteInput)}>
            {renderPriority(props, render.item, render.index)}
          </div>
        </td>
      )}
      <td {...stylex.props(ledgerRecordStyles.cell, styles.thirdColumn)}>
        <span {...stylex.props(styles.mobileLabel)}>{labels.thirdColumn}</span>
        {props.renderThirdColumn?.(render.item, render.index)}
      </td>
      <AliasEditorActionsCell {...props} />
    </tr>
  )
}

export function AliasEditorEmptyRow({
  label,
  columnCount,
}: {
  label: string
  columnCount: number
}) {
  return (
    <tr {...stylex.props(ledgerRecordStyles.record, styles.empty)} aria-rowindex={2}>
      <td {...stylex.props(ledgerRecordStyles.cell, styles.emptyCell)} colSpan={columnCount}>
        {label}
      </td>
    </tr>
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
  const headerCellStyle = [ledgerRecordStyles.cell, splitRoutingColumns && styles.headerCellNowrap]
  return (
    <>
      <th scope="col" {...stylex.props(...headerCellStyle)}>
        {labels.id}
      </th>
      <th scope="col" {...stylex.props(...headerCellStyle)}>
        {labels.alias}
      </th>
      {extraColumn && (
        <th scope="col" {...stylex.props(...headerCellStyle)}>
          {extraColumn.label}
        </th>
      )}
      {splitRoutingColumns && (
        <>
          <th scope="col" {...stylex.props(...headerCellStyle)}>
            {labels.reasoning ?? 'Reasoning policy'}
          </th>
          <th scope="col" {...stylex.props(...headerCellStyle)}>
            {labels.weight ?? 'Weight'}
          </th>
          <th scope="col" {...stylex.props(...headerCellStyle)}>
            {labels.priority ?? 'Priority'}
          </th>
        </>
      )}
      {!splitRoutingColumns && (
        <th scope="col" {...stylex.props(...headerCellStyle)}>
          {labels.weight} / {labels.priority}
        </th>
      )}
      <th scope="col" {...stylex.props(...headerCellStyle)}>
        {thirdColumnLabel ?? labels.thirdColumn}
      </th>
      {!hideActionsHeader && (
        <th
          scope="col"
          aria-label={removeColumnLabel ?? labels.actions}
          {...stylex.props(...headerCellStyle)}
        />
      )}
    </>
  )
}
