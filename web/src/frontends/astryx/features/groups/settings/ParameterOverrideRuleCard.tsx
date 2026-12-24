import {
  Badge,
  Button,
  Card,
  Code,
  Divider,
  Icon,
  IconButton,
  Stack,
  StackItem,
} from '@astryxdesign/core'
import { ArrowDown, ArrowUp, ChevronDown, ChevronUp, Copy, Trash2 } from 'lucide-react'

import {
  ParameterOverrideRuleParams,
  type ParameterRuleHandlers,
  type ParameterRuleOptions,
} from './ParameterOverrideRuleParams'
import {
  ruleInvalid,
  type RuleErrors,
  type RuleRow,
  type RuleSummary,
  type Translate,
} from './parameter-override-rules'

export interface ParameterOverrideRuleCardProps extends ParameterRuleHandlers {
  row: RuleRow
  index: number
  count: number
  instanceId: string
  disabled: boolean
  errors: RuleErrors | undefined
  summary: RuleSummary | undefined
  matches: number | undefined
  switchBlocked: boolean
  options: ParameterRuleOptions
  tr: Translate
  onToggleOpen: (row: RuleRow) => void
  onMove: (index: number, offset: -1 | 1) => void
  onCopy: (index: number) => void
  onRemove: (index: number) => void
}

/**
 * One override rule: a collapsed summary row (match tags + value chips) that
 * expands into the full editor. Collapsing is the default because an operator
 * usually scans which parameters a group overrides before editing any of them.
 */
export function ParameterOverrideRuleCard({
  row,
  index,
  count,
  instanceId,
  disabled,
  errors,
  summary,
  matches,
  switchBlocked,
  options,
  tr,
  onToggleOpen,
  onMove,
  onCopy,
  onRemove,
  ...handlers
}: ParameterOverrideRuleCardProps) {
  function protocolLabel(value: string): string {
    return value || tr('group.settings.parameterOverrides.allProtocols')
  }

  function modelLabel(target: RuleRow): string {
    return target.model.trim() || tr('group.settings.parameterOverrides.allModels')
  }

  const invalid = ruleInvalid(errors)

  return (
    <Stack as="article" gap={0}>
      {index > 0 && <Divider />}
      <Card variant={invalid ? 'muted' : 'transparent'} padding={0}>
        <Stack direction="horizontal" align="center" justify="between" gap={2} padding={2}>
          <StackItem size="fill">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              label={`${index + 1} ${protocolLabel(row.protocol)} ${modelLabel(row)}`}
              aria-expanded={row.open}
              aria-controls={`${instanceId}-rule-${row.key}`}
              onClick={() => onToggleOpen(row)}
            >
              <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
                <Icon icon={row.open ? ChevronUp : ChevronDown} size="sm" />
                <Code color="secondary">{index + 1}</Code>
                <Badge
                  variant={row.protocol ? 'info' : 'neutral'}
                  label={protocolLabel(row.protocol)}
                />
                <Badge
                  variant={row.model.trim() ? 'info' : 'neutral'}
                  label={modelLabel(row)}
                />
                {summary?.chips.map((chip) => (
                  <Badge
                    key={chip.key}
                    variant={chip.op === 'remove' ? 'warning' : 'neutral'}
                    label={
                      chip.op === 'remove'
                        ? `− ${chip.path}`
                        : `${chip.path}: ${chip.value}`
                    }
                  />
                ))}
                {summary !== undefined && summary.overflow > 0 && (
                  <Badge variant="neutral" label={`+${summary.overflow}`} />
                )}
              </Stack>
            </Button>
          </StackItem>
          <Stack direction="horizontal" align="center" gap={1}>
            <IconButton
              variant="ghost"
              size="sm"
              label={tr('group.settings.parameterOverrides.moveUp')}
              isDisabled={disabled || index === 0}
              onClick={() => onMove(index, -1)}
              icon={<Icon icon={ArrowUp} size="sm" />}
            />
            <IconButton
              variant="ghost"
              size="sm"
              label={tr('group.settings.parameterOverrides.moveDown')}
              isDisabled={disabled || index === count - 1}
              onClick={() => onMove(index, 1)}
              icon={<Icon icon={ArrowDown} size="sm" />}
            />
            <IconButton
              variant="ghost"
              size="sm"
              label={tr('group.settings.parameterOverrides.copy')}
              isDisabled={disabled}
              onClick={() => onCopy(index)}
              icon={<Icon icon={Copy} size="sm" />}
            />
            <IconButton
              variant="ghost"
              size="sm"
              label={tr('group.settings.parameterOverrides.deleteRule')}
              isDisabled={disabled}
              onClick={() => onRemove(index)}
              icon={<Icon icon={Trash2} size="sm" />}
            />
          </Stack>
        </Stack>

        {row.open && (
          <ParameterOverrideRuleParams
            row={row}
            errors={errors}
            options={options}
            matches={matches}
            instanceId={instanceId}
            disabled={disabled}
            switchBlocked={switchBlocked}
            tr={tr}
            {...handlers}
          />
        )}
      </Card>
    </Stack>
  )
}
