import {
  Badge,
  Card,
  Divider,
  Icon,
  IconButton,
  Stack,
  Text,
  Toolbar,
  Tooltip,
} from '@astryxdesign/core'
import { CircleAlert, CircleHelp, CircleOff, PencilLine, RotateCcw } from 'lucide-react'
import type { ReactNode } from 'react'

function HintButton({ label, help }: { label: string; help: string }) {
  return (
    <Tooltip content={help}>
      <IconButton
        label={`${label} · ${help}`}
        icon={<Icon icon={CircleHelp} size="xsm" />}
        variant="ghost"
        size="sm"
        type="button"
      />
    </Tooltip>
  )
}

function ActionButton({
  actionLabel,
  label,
  overridden,
  disabled,
  onToggle,
}: {
  actionLabel: string
  label: string
  overridden: boolean
  disabled: boolean
  onToggle: () => void
}) {
  return (
    <Tooltip content={actionLabel}>
      <IconButton
        label={`${actionLabel} · ${label}`}
        icon={
          overridden ? <Icon icon={RotateCcw} size="sm" /> : <Icon icon={PencilLine} size="sm" />
        }
        variant="ghost"
        size="sm"
        type="button"
        aria-pressed={overridden}
        isDisabled={disabled}
        onClick={onToggle}
      />
    </Tooltip>
  )
}

export interface SettingRowProps {
  label: string
  value: string
  help?: string
  sourceLabel: string
  actionLabel: string
  overridden?: boolean
  pendingRestore?: boolean
  locked?: boolean
  disabled?: boolean
  divided?: boolean
  onToggle: () => void
  control?: ReactNode
}

export function SettingRow({
  label,
  value,
  help,
  sourceLabel,
  actionLabel,
  overridden = false,
  pendingRestore = false,
  locked = false,
  disabled = false,
  divided = true,
  onToggle,
  control,
}: SettingRowProps) {
  return (
    <Stack gap={0}>
      <Card variant={overridden ? 'muted' : 'transparent'} padding={2}>
        <Toolbar
          label={label}
          startContent={
            <Stack direction="horizontal" align="center" gap={1}>
              <Text
                as="span"
                type="body"
                weight="semibold"
                color={overridden ? 'primary' : 'secondary'}
              >
                {label}
              </Text>
              {help !== undefined && <HintButton label={label} help={help} />}
            </Stack>
          }
          endContent={
            <Stack direction="horizontal" align="center" wrap="wrap" gap={2}>
              {(pendingRestore || locked) && (
                <Badge
                  variant={locked ? 'neutral' : 'warning'}
                  label={sourceLabel}
                  icon={
                    locked ? (
                      <Icon icon={CircleOff} size="xsm" />
                    ) : (
                      <Icon icon={CircleAlert} size="xsm" />
                    )
                  }
                />
              )}
              {overridden ? (
                control
              ) : (
                <Text as="span" type="body">
                  {value}
                </Text>
              )}
              {!locked && (
                <ActionButton
                  actionLabel={actionLabel}
                  label={label}
                  overridden={overridden}
                  disabled={disabled}
                  onToggle={onToggle}
                />
              )}
            </Stack>
          }
        />
      </Card>
      {divided && <Divider />}
    </Stack>
  )
}

export interface SettingBlockProps {
  title: string
  help?: string
  meta?: string
  sourceLabel: string
  actionLabel: string
  overridden?: boolean
  pendingRestore?: boolean
  disabled?: boolean
  onToggle: () => void
  children?: ReactNode
}

export function SettingBlock({
  title,
  help,
  meta,
  sourceLabel,
  actionLabel,
  overridden = false,
  pendingRestore = false,
  disabled = false,
  onToggle,
  children,
}: SettingBlockProps) {
  return (
    <Card variant={overridden ? 'muted' : 'transparent'} padding={overridden ? 3 : 0}>
      <Stack as="article" gap={3}>
        <Toolbar
          label={title}
          startContent={
            <Stack direction="horizontal" align="center" gap={1}>
              <Text
                as="span"
                type="body"
                weight="semibold"
                color={overridden ? 'primary' : 'secondary'}
              >
                {title}
              </Text>
              {help !== undefined && <HintButton label={title} help={help} />}
            </Stack>
          }
          endContent={
            <Stack direction="horizontal" align="center" gap={2}>
              {meta !== undefined && (
                <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
                  {meta}
                </Text>
              )}
              {pendingRestore && (
                <Badge
                  variant="warning"
                  label={sourceLabel}
                  icon={<Icon icon={CircleAlert} size="xsm" />}
                />
              )}
              <ActionButton
                actionLabel={actionLabel}
                label={title}
                overridden={overridden}
                disabled={disabled}
                onToggle={onToggle}
              />
            </Stack>
          }
        />
        {children}
      </Stack>
    </Card>
  )
}
