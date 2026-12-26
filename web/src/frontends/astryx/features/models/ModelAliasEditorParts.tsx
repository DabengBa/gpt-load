import type { ReactNode } from 'react'

import { Badge, Button, Code, HStack, Icon, IconButton, Text, TextInput } from '@astryxdesign/core'
import { TableCell, TableHeaderCell, TableRow } from '@astryxdesign/core/Table'
import { ChevronDown, ChevronRight, X } from 'lucide-react'

import { FieldError } from './ModelAliasFieldError'
import type {
  ModelAliasEditorLabels,
  ModelDraftKey,
  ModelDraftValue,
} from '@shared/domain/models/model-draft'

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
    <HStack align="center" gap={1}>
      <TextInput
        label={props.labels.priority}
        width={60}
        id={id}
        isLabelHidden
        size="sm"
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
    </HStack>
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
    <TableRow key={render.key} aria-rowindex={renderIndex + 2}>
      <TableCell colSpan={columnCount}>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          label={render.group.clientModel}
          aria-expanded={!collapsedGroups.has(render.group.clientModel)}
          isDisabled={disabled}
          icon={
            <Icon
              icon={collapsedGroups.has(render.group.clientModel) ? ChevronRight : ChevronDown}
              size="sm"
            />
          }
          endContent={
            <Badge variant="neutral" label={String(render.group.rows.length)} />
          }
          onClick={() => toggleGroup(render.group.clientModel)}
        />
      </TableCell>
    </TableRow>
  )
}

function AliasEditorIdCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, visibleModelIDError } = props
  const error = visibleModelIDError(render.item, render.index)
  const fieldId = `${instanceId}-model-id-${render.index}`
  return (
    <TableCell>
      <HStack align="center" gap={1}>
        {render.item.editable_id ? (
          <TextInput
            label={labels.id}
            id={fieldId}
            isLabelHidden
            size="sm"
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
          <Code aria-describedby={error !== '' ? `${fieldId}-error` : undefined}>
            {render.item.id}
          </Code>
        )}
        {error !== '' && <FieldError id={fieldId} error={error} />}
      </HStack>
    </TableCell>
  )
}

function AliasEditorAliasCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, visibleModelAliasError } = props
  const error = visibleModelAliasError(render.item, render.index)
  const fieldId = `${instanceId}-model-alias-${render.index}`
  return (
    <TableCell>
      <HStack align="center" gap={1}>
        <TextInput
          label={labels.aliasFor(render.item.id)}
          width={136}
          id={fieldId}
          isLabelHidden
          size="sm"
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
      </HStack>
    </TableCell>
  )
}

function AliasEditorWeightCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, instanceId, splitRoutingColumns, visibleWeightError } = props
  const error = visibleWeightError(render.index)
  const fieldId = `${instanceId}-model-weight-${render.index}`
  return (
    <TableCell>
      <HStack align="center" gap={2}>
        <HStack align="center" gap={1}>
          <TextInput
            label={labels.weight}
            width={60}
            id={fieldId}
            size="sm"
            isLabelHidden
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
        </HStack>
        {!splitRoutingColumns && renderPriority(props, render.item, render.index)}
      </HStack>
    </TableCell>
  )
}

function AliasEditorActionsCell<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, disabled, labels, removeIcon, renderRowActions } = props
  return (
    <TableCell>
      <HStack align="center" justify="end" gap={1}>
        {renderRowActions?.(render.item, render.index)}
        <IconButton
          variant="ghost"
          size="sm"
          isDisabled={disabled}
          label={labels.removeFor(render.item.id || labels.manualId)}
          icon={removeIcon ?? <Icon icon={X} size="sm" />}
          onClick={() => props.removeRow(render.index)}
        />
      </HStack>
    </TableCell>
  )
}

export function AliasEditorRecordRow<T extends ModelDraftValue>(props: AliasEditorRowProps<T>) {
  const { render, renderIndex, extraColumn, splitRoutingColumns } = props
  return (
    <TableRow
      key={render.key}
      data-testid="model-alias-editor__record"
      aria-rowindex={renderIndex + 2}
    >
      <AliasEditorIdCell {...props} />
      <AliasEditorAliasCell {...props} />
      {extraColumn && (
        <TableCell>{extraColumn.render(render.item, render.index)}</TableCell>
      )}
      {splitRoutingColumns && (
        <TableCell>{props.renderReasoningColumn?.(render.item, render.index)}</TableCell>
      )}
      <AliasEditorWeightCell {...props} />
      {splitRoutingColumns && (
        <TableCell>{renderPriority(props, render.item, render.index)}</TableCell>
      )}
      <TableCell>{props.renderThirdColumn?.(render.item, render.index)}</TableCell>
      <AliasEditorActionsCell {...props} />
    </TableRow>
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
    <TableRow aria-rowindex={2}>
      <TableCell colSpan={columnCount}>
        <Text type="supporting" color="secondary">
          {label}
        </Text>
      </TableCell>
    </TableRow>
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
      <TableHeaderCell scope="col">{labels.id}</TableHeaderCell>
      <TableHeaderCell scope="col">{labels.alias}</TableHeaderCell>
      {extraColumn && <TableHeaderCell scope="col">{extraColumn.label}</TableHeaderCell>}
      {splitRoutingColumns && (
        <>
          <TableHeaderCell scope="col">{labels.reasoning ?? 'Reasoning policy'}</TableHeaderCell>
          <TableHeaderCell scope="col">{labels.weight ?? 'Weight'}</TableHeaderCell>
          <TableHeaderCell scope="col">{labels.priority ?? 'Priority'}</TableHeaderCell>
        </>
      )}
      {!splitRoutingColumns && (
        <TableHeaderCell scope="col">
          {labels.weight} / {labels.priority}
        </TableHeaderCell>
      )}
      <TableHeaderCell scope="col">{thirdColumnLabel ?? labels.thirdColumn}</TableHeaderCell>
      {!hideActionsHeader && (
        <TableHeaderCell scope="col" aria-label={removeColumnLabel ?? labels.actions} />
      )}
    </>
  )
}
