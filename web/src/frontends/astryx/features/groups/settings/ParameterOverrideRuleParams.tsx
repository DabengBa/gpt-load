import {
  Badge,
  Button,
  Code,
  Divider,
  Icon,
  IconButton,
  Selector,
  Stack,
  StackItem,
  Text,
  TextArea,
  TextInput,
  Tooltip,
} from '@astryxdesign/core'
import { HelpCircle, Plus, X } from 'lucide-react'

import { InlineNotice } from '../../../components/InlineNotice'
import { monoInputStyle } from '../../../components/mono-input-style'
import { useMotionList } from '../../../theme/use-motion-list'
import {
  pathsCrossing as pathsCross,
  type ParamRow,
  type RuleErrors,
  type RuleRow,
  type Translate,
} from './parameter-override-rules'

interface ParameterRuleOption {
  value: string
  label: string
}

export interface ParameterRuleOptions {
  protocols: ParameterRuleOption[]
  operations: ParameterRuleOption[]
  kinds: ParameterRuleOption[]
  booleans: ParameterRuleOption[]
}

export interface ParameterRuleHandlers {
  onUpdateRule: (key: number, patch: Partial<RuleRow>) => void
  onUpdateParam: (rowKey: number, paramKey: number, patch: Partial<ParamRow>) => void
  onSetParamOp: (row: RuleRow, param: ParamRow, value: string) => void
  onSetParamKind: (row: RuleRow, param: ParamRow, value: string) => void
  onSetParamValue: (row: RuleRow, param: ParamRow, text: string) => void
  onRemoveParam: (row: RuleRow, key: number) => void
  onAddParam: (row: RuleRow) => void
  onToggleJSON: (row: RuleRow) => void
  onFormatSetText: (row: RuleRow) => void
}

interface ParameterOverrideRuleParamsProps extends ParameterRuleHandlers {
  row: RuleRow
  errors: RuleErrors | undefined
  options: ParameterRuleOptions
  matches: number | undefined
  instanceId: string
  disabled: boolean
  switchBlocked: boolean
  tr: Translate
}

/**
 * The expanded half of a rule: match selectors plus the set/remove body. It is a
 * sibling of the rule card rather than a child so the collapsed summary stays a
 * cheap render while this only mounts when a rule is open.
 */
type RuleParamsProps = ParameterOverrideRuleParamsProps

function MatchFields(props: RuleParamsProps) {
  const { row, errors, options, matches, instanceId, disabled, tr, onUpdateRule } = props
  const protocolOptions = options.protocols
  return (
    <Stack gap={1}>
      <Text as="span" type="supporting" weight="semibold" color="secondary">
        {tr('group.settings.parameterOverrides.match')}
      </Text>
      <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
        <Selector
          label={tr('group.settings.parameterOverrides.protocol')}
          isLabelHidden
          options={protocolOptions}
          value={row.protocol}
          size="sm"
          isDisabled={disabled}
          onChange={(value) => onUpdateRule(row.key, { protocol: value })}
        />
        <StackItem size="fill">
          <TextInput
            ref={(el) => {
              if (el) el.setAttribute('list', `${instanceId}-models`)
            }}
            id={`${instanceId}-model-${row.key}`}
            label={tr('group.settings.parameterOverrides.model')}
            isLabelHidden
            size="sm"
            value={row.model}
            placeholder={tr('group.settings.parameterOverrides.allModels')}
            status={
              errors?.model !== undefined ? { type: 'error', message: errors.model } : undefined
            }
            isDisabled={disabled}
            autoComplete="off"
            onChange={(value) => onUpdateRule(row.key, { model: value })}
          />
        </StackItem>
        {matches !== undefined && (
          <Badge
            variant={matches === 0 ? 'warning' : 'neutral'}
            label={
              matches === 0
                ? tr('group.settings.parameterOverrides.modelNoMatch')
                : tr('group.settings.parameterOverrides.modelMatch', {
                    count: matches,
                  })
            }
          />
        )}
      </Stack>
    </Stack>
  )
}

function ParamList(props: RuleParamsProps) {
  const {
    row,
    errors,
    options,
    instanceId,
    disabled,
    tr,
    onUpdateParam,
    onSetParamOp,
    onSetParamKind,
    onSetParamValue,
    onRemoveParam,
  } = props
  const listRef = useMotionList<HTMLDivElement>()
  return (
    <Stack ref={listRef} gap={2}>
      {row.params
        .filter(({ op }) => !row.json || op === 'remove')
        .map((param) => (
          <ParameterRuleParam
            key={param.key}
            param={param}
            row={row}
            errors={errors}
            options={options}
            instanceId={instanceId}
            disabled={disabled}
            tr={tr}
            onUpdateParam={onUpdateParam}
            onSetParamOp={onSetParamOp}
            onSetParamKind={onSetParamKind}
            onSetParamValue={onSetParamValue}
            onRemoveParam={onRemoveParam}
          />
        ))}
    </Stack>
  )
}

function ParamsFoot(props: RuleParamsProps) {
  const { row, disabled, switchBlocked, tr, onAddParam, onFormatSetText, onToggleJSON } = props
  return (
    <Stack direction="horizontal" align="center" justify="between" gap={2} wrap="wrap">
      <Button
        variant="ghost"
        size="sm"
        isDisabled={disabled}
        onClick={() => onAddParam(row)}
        icon={<Icon icon={Plus} size="sm" />}
        label={
          row.json
            ? tr('group.settings.parameterOverrides.addRemovePath')
            : tr('group.settings.parameterOverrides.addParam')
        }
      />
      <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
        {row.json && (
          <Button
            variant="ghost"
            size="sm"
            isDisabled={disabled || !row.setText.trim()}
            onClick={() => onFormatSetText(row)}
            label={tr('group.settings.parameterOverrides.formatJSON')}
          />
        )}
        <Button
          variant="ghost"
          size="sm"
          isDisabled={disabled || switchBlocked}
          onClick={() => onToggleJSON(row)}
          label={
            row.json
              ? tr('group.settings.parameterOverrides.toRows')
              : tr('group.settings.parameterOverrides.toJSON')
          }
        />
        <Tooltip
          content={`${tr('group.settings.parameterOverrides.pathHint')}　${tr('group.settings.parameterOverrides.mergeHint')}`}
        >
          <IconButton
            variant="ghost"
            size="sm"
            label={tr('group.settings.parameterOverrides.pathHint')}
            icon={<Icon icon={HelpCircle} size="sm" />}
          />
        </Tooltip>
      </Stack>
    </Stack>
  )
}

function SetTextArea(props: RuleParamsProps) {
  const { row, errors, instanceId, disabled, tr, onUpdateRule } = props
  return (
    <TextArea
      id={`${instanceId}-set-${row.key}`}
      label={tr('group.settings.parameterOverrides.setLabel')}
      isLabelHidden
      width="100%"
      controlStyle={monoInputStyle}
      value={row.setText}
      status={errors?.set !== undefined ? { type: 'error', message: errors.set } : undefined}
      isDisabled={disabled}
      hasSpellCheck={false}
      onChange={(value) => onUpdateRule(row.key, { setText: value })}
    />
  )
}

export function ParameterOverrideRuleParams(props: RuleParamsProps) {
  const { row, errors, instanceId, tr } = props
  const pathsCrossing = pathsCross(row)
  return (
    <Stack gap={0}>
      <Divider />
      <Stack id={`${instanceId}-rule-${row.key}`} gap={3} padding={3}>
        <MatchFields {...props} />
        <Stack gap={2}>
          <Text as="span" type="supporting" weight="semibold" color="secondary">
            {tr('group.settings.parameterOverrides.params')}
          </Text>
          <Stack gap={2}>
            {row.json && <SetTextArea {...props} />}
            {(!row.json || row.params.some(({ op }) => op === 'remove')) && <ParamList {...props} />}
            {pathsCrossing && (
              <InlineNotice tone="warning" appearance="ledger-hint">
                {tr('group.settings.parameterOverrides.pathsCross')}
              </InlineNotice>
            )}
            <ParamsFoot {...props} />
          </Stack>
        </Stack>
        {errors?.action !== undefined && <InlineNotice tone="danger">{errors.action}</InlineNotice>}
      </Stack>
    </Stack>
  )
}

interface ParameterRuleParamProps {
  param: ParamRow
  row: RuleRow
  errors: RuleErrors | undefined
  options: ParameterRuleOptions
  instanceId: string
  disabled: boolean
  tr: Translate
  onUpdateParam: ParameterRuleHandlers['onUpdateParam']
  onSetParamOp: ParameterRuleHandlers['onSetParamOp']
  onSetParamKind: ParameterRuleHandlers['onSetParamKind']
  onSetParamValue: ParameterRuleHandlers['onSetParamValue']
  onRemoveParam: ParameterRuleHandlers['onRemoveParam']
}

function ParameterRuleParam({
  param,
  row,
  errors,
  options,
  instanceId,
  disabled,
  tr,
  onUpdateParam,
  onSetParamOp,
  onSetParamKind,
  onSetParamValue,
  onRemoveParam,
}: ParameterRuleParamProps) {
  const paramError = errors?.params.get(param.key)
  return (
    <Stack direction="horizontal" align="start" gap={2} wrap="wrap">
      {/* JSON 视图下 set 归 textarea，行只可能是删除，下拉就成了死控件。 */}
      {row.json ? (
        <Badge variant="neutral" label={tr('group.settings.parameterOverrides.opRemove')} />
      ) : (
        <Selector
          label={tr('group.settings.parameterOverrides.paramAction')}
          isLabelHidden
          options={options.operations}
          value={param.op}
          size="sm"
          isDisabled={disabled}
          onChange={(value) => onSetParamOp(row, param, value)}
        />
      )}
      <StackItem size="fill">
        <TextInput
          id={`${instanceId}-path-${param.key}`}
          label={tr('group.settings.parameterOverrides.paramPath')}
          isLabelHidden
          size="sm"
          width="100%"
          controlStyle={monoInputStyle}
          value={param.path}
          placeholder={param.op === 'remove' ? 'generationConfig/topP' : 'thinking/type'}
          status={paramError !== undefined ? { type: 'error', message: paramError } : undefined}
          isDisabled={disabled}
          hasSpellCheck={false}
          onChange={(value) => onUpdateParam(row.key, param.key, { path: value })}
        />
      </StackItem>
      {param.op === 'set' && (
        <>
          <Selector
            label={tr('group.settings.parameterOverrides.paramKind')}
            isLabelHidden
            options={options.kinds}
            value={param.kind}
            size="sm"
            isDisabled={disabled}
            onChange={(value) => onSetParamKind(row, param, value)}
          />
          {/* 值控件跟着类型走：布尔只有两个取值，空值没有值可填。 */}
          {param.kind === 'null' ? (
            <Code color="secondary" aria-hidden>
              —
            </Code>
          ) : param.kind === 'boolean' ? (
            <Selector
              label={tr('group.settings.parameterOverrides.paramValue')}
              isLabelHidden
              options={options.booleans}
              value={param.valueText.trim() === 'false' ? 'false' : 'true'}
              size="sm"
              isDisabled={disabled}
              onChange={(value) => onUpdateParam(row.key, param.key, { valueText: value })}
            />
          ) : (
            <StackItem size="fill">
              <TextInput
                label={tr('group.settings.parameterOverrides.paramValue')}
                isLabelHidden
                size="sm"
                width="100%"
                controlStyle={monoInputStyle}
                isDisabled={disabled}
                value={param.valueText}
                placeholder={param.kind === 'json' ? '["\\n\\n"]' : '0.7'}
                hasSpellCheck={false}
                onChange={(value) => onUpdateParam(row.key, param.key, { valueText: value })}
                onBlur={(event) =>
                  onSetParamValue(row, param, (event.target as HTMLInputElement).value)
                }
              />
            </StackItem>
          )}
        </>
      )}
      <IconButton
        variant="ghost"
        size="sm"
        label={tr('group.settings.parameterOverrides.deleteParam')}
        isDisabled={disabled}
        onClick={() => onRemoveParam(row, param.key)}
        icon={<Icon icon={X} size="sm" />}
      />
    </Stack>
  )
}
