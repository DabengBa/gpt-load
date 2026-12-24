import {
  Button,
  IconButton,
  Selector,
  TextArea,
  TextInput,
  Tooltip,
  Icon,
  HStack,
  Stack,
  Text,
} from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { Plus, X } from 'lucide-react'

import { InlineNotice } from '../../../components/InlineNotice'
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
    <Stack xstyle={styles.field}>
      <Text as="span" type="inherit" xstyle={styles.fieldLabel}>
        {tr('group.settings.parameterOverrides.match')}
      </Text>
      <Stack xstyle={styles.matchInputs}>
        <Selector
          label={tr('group.settings.parameterOverrides.protocol')}
          isLabelHidden
          options={protocolOptions}
          value={row.protocol}
          size="sm"
          isDisabled={disabled}
          onChange={(value) => onUpdateRule(row.key, { protocol: value })}
          controlXstyle={styles.protocolSelect}
        />
        <Text as="span" type="inherit" xstyle={styles.modelCell}>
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
        </Text>
        {matches !== undefined && (
          <Text as="span" type="inherit" xstyle={[styles.count, matches === 0 && styles.countZero]}>
            {matches === 0
              ? tr('group.settings.parameterOverrides.modelNoMatch')
              : tr('group.settings.parameterOverrides.modelMatch', {
                  count: matches,
                })}
          </Text>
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
    <Stack ref={listRef} xstyle={styles.params}>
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
    <HStack xstyle={styles.paramsFoot}>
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
        xstyle={styles.linkButton}
      />
      <Text as="span" type="inherit" xstyle={styles.paramsActions}>
        {row.json && (
          <Button
            variant="ghost"
            size="sm"
            isDisabled={disabled || !row.setText.trim()}
            onClick={() => onFormatSetText(row)}
            label={tr('group.settings.parameterOverrides.formatJSON')}
            xstyle={styles.linkButton}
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
          xstyle={styles.linkButton}
        />
        <Tooltip
          content={`${tr('group.settings.parameterOverrides.pathHint')}　${tr('group.settings.parameterOverrides.mergeHint')}`}
        >
          <IconButton
            variant="ghost"
            size="sm"
            xstyle={styles.hint}
            label={tr('group.settings.parameterOverrides.pathHint')}
            icon={
              <Text as="span" type="inherit" aria-hidden="true">
                ?
              </Text>
            }
          />
        </Tooltip>
      </Text>
    </HStack>
  )
}

function SetTextArea(props: RuleParamsProps) {
  const { row, errors, instanceId, disabled, tr, onUpdateRule } = props
  return (
    <fieldset disabled={disabled} {...stylex.props(styles.controlFieldset)}>
      <TextArea
        id={`${instanceId}-set-${row.key}`}
        label={tr('group.settings.parameterOverrides.setLabel')}
        isLabelHidden
        width="100%"
        value={row.setText}
        status={errors?.set !== undefined ? { type: 'error', message: errors.set } : undefined}
        isDisabled={disabled}
        hasSpellCheck={false}
        onChange={(value) => onUpdateRule(row.key, { setText: value })}
      />
    </fieldset>
  )
}

export function ParameterOverrideRuleParams(props: RuleParamsProps) {
  const { row, errors, instanceId, tr } = props
  const pathsCrossing = pathsCross(row)
  return (
    <Stack id={`${instanceId}-rule-${row.key}`} xstyle={styles.ruleBody}>
      <MatchFields {...props} />
      <Stack xstyle={[styles.field, styles.fieldParams]}>
        <Text as="span" type="inherit" xstyle={styles.fieldLabel}>
          {tr('group.settings.parameterOverrides.params')}
        </Text>
        <Stack xstyle={styles.paramsStack}>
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
    <Stack key={param.key} xstyle={[styles.param, param.op === 'remove' && styles.paramDrop]}>
      {/* JSON 视图下 set 归 textarea，行只可能是删除，下拉就成了死控件。 */}
      {row.json ? (
        <Text as="span" type="inherit" xstyle={styles.opStatic}>
          {tr('group.settings.parameterOverrides.opRemove')}
        </Text>
      ) : (
        <Text as="div" type="inherit" display="block" xstyle={styles.op}>
          <Selector
            label={tr('group.settings.parameterOverrides.paramAction')}
            isLabelHidden
            options={options.operations}
            value={param.op}
            size="sm"
            isDisabled={disabled}
            onChange={(value) => onSetParamOp(row, param, value)}
          />
        </Text>
      )}
      <Text as="div" type="inherit" display="block" xstyle={styles.pathCell}>
        <fieldset disabled={disabled} {...stylex.props(styles.controlFieldset)}>
          <TextInput
            id={`${instanceId}-path-${param.key}`}
            label={tr('group.settings.parameterOverrides.paramPath')}
            isLabelHidden
            size="sm"
            width="100%"
            value={param.path}
            placeholder={param.op === 'remove' ? 'generationConfig/topP' : 'thinking/type'}
            status={paramError !== undefined ? { type: 'error', message: paramError } : undefined}
            isDisabled={disabled}
            hasSpellCheck={false}
            onChange={(value) => onUpdateParam(row.key, param.key, { path: value })}
          />
        </fieldset>
      </Text>
      {param.op === 'set' && (
        <>
          <Text as="div" type="inherit" display="block" xstyle={styles.kind}>
            <Selector
              label={tr('group.settings.parameterOverrides.paramKind')}
              isLabelHidden
              options={options.kinds}
              value={param.kind}
              size="sm"
              isDisabled={disabled}
              onChange={(value) => onSetParamKind(row, param, value)}
            />
          </Text>
          {/* 值控件跟着类型走：布尔只有两个取值，空值没有值可填。 */}
          {param.kind === 'null' ? (
            <Text as="span" type="inherit" xstyle={styles.valueNone} aria-hidden>
              —
            </Text>
          ) : param.kind === 'boolean' ? (
            <Text as="div" type="inherit" display="block" xstyle={styles.bool}>
              <Selector
                label={tr('group.settings.parameterOverrides.paramValue')}
                isLabelHidden
                options={options.booleans}
                value={param.valueText.trim() === 'false' ? 'false' : 'true'}
                size="sm"
                isDisabled={disabled}
                onChange={(value) => onUpdateParam(row.key, param.key, { valueText: value })}
              />
            </Text>
          ) : (
            <fieldset disabled={disabled} {...stylex.props(styles.controlFieldset)}>
              <TextInput
                label={tr('group.settings.parameterOverrides.paramValue')}
                isLabelHidden
                size="sm"
                width="100%"
                isDisabled={disabled}
                value={param.valueText}
                placeholder={param.kind === 'json' ? '["\\n\\n"]' : '0.7'}
                hasSpellCheck={false}
                onChange={(value) => onUpdateParam(row.key, param.key, { valueText: value })}
                onBlur={(event) =>
                  onSetParamValue(row, param, (event.target as HTMLInputElement).value)
                }
              />
            </fieldset>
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

const styles = stylex.create({
  bool: {
    minWidth: '92px',
  },
  count: {
    alignSelf: 'center',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    fontVariantNumeric: 'tabular-nums',
    whiteSpace: 'nowrap',
  },
  countZero: {
    color: 'var(--color-warning)',
    fontWeight: 600,
  },
  controlFieldset: {
    borderWidth: 0,
    minWidth: 0,
    padding: 0,
    margin: 0,
  },
  errorText: {
    color: 'var(--color-danger)',
    fontSize: 'var(--text-label-xs)',
    lineHeight: 'var(--line-normal)',
  },
  field: {
    display: 'grid',
    gap: '6px',
  },
  fieldLabel: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
    fontWeight: 600,
  },
  fieldParams: {},
  hint: {
    display: 'grid',
    width: '18px',
    height: '18px',
    placeItems: 'center',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'transparent',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    fontWeight: 650,
    cursor: 'help',
    padding: 0,
  },
  input: {
    width: '100%',
    minHeight: 'var(--control-sm)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-text)',
    paddingLeft: '8px',
    paddingRight: '8px',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-label-xs)',
  },
  inputInvalid: {
    borderColor: 'var(--color-danger)',
  },
  kind: {
    minWidth: '92px',
  },
  linkButton: {
    paddingLeft: 0,
    paddingRight: 0,
    color: 'var(--color-action)',
    fontWeight: 560,
  },
  matchInputs: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 170px) minmax(0, 1fr) auto',
    alignItems: 'start',
    gap: 'var(--space-2)',
  },
  modelCell: {
    display: 'grid',
    minWidth: 0,
    gap: '4px',
  },
  op: {
    minWidth: '96px',
  },
  opStatic: {
    alignSelf: 'center',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    fontWeight: 600,
    paddingTop: '5px',
    paddingBottom: '5px',
  },
  param: {
    display: 'grid',
    gridTemplateColumns: 'auto minmax(0, 1fr) auto minmax(0, 1fr) auto',
    alignItems: 'start',
    gap: '6px',
  },
  paramDrop: {
    gridTemplateColumns: 'auto minmax(0, 1fr) auto',
  },
  params: {
    display: 'grid',
    gap: '6px',
  },
  paramsActions: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  paramsFoot: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
  },
  paramsStack: {
    display: 'grid',
    gap: 'var(--space-2)',
  },

  pathCell: {
    display: 'grid',
    minWidth: 0,
    gap: '4px',
  },
  protocolSelect: {
    minWidth: 0,
  },
  ruleBody: {
    display: 'grid',
    gap: 'var(--space-3)',
    borderTopWidth: '1px',
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-subtle)',
    paddingTop: 'var(--space-3)',
    paddingBottom: 'var(--space-3)',
    paddingLeft: '12px',
    paddingRight: '12px',
  },

  valueNone: {
    alignSelf: 'center',
    color: 'var(--color-text-faint)',
    paddingLeft: '6px',
  },
})
