import * as stylex from '@stylexjs/stylex'
import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
import { Badge, IconButton, Tooltip, Icon, VStack, Text } from '@astryxdesign/core'
import { CircleAlert, CircleHelp, CircleOff, PencilLine, RotateCcw } from 'lucide-react'
import { useState, type ReactNode } from 'react'

const narrowRow = '@media (max-width: 800px)'
const noHover = '@media (hover: none)'
const narrowBlock = '@media (max-width: 560px)'

const styles = stylex.create({
  hint: {
    display: 'inline-flex',
    flex: 'none',
    alignItems: 'center',
    justifyContent: 'center',
    width: '18px',
    height: '18px',
    borderWidth: 0,
    borderRadius: 'var(--radius-tag)',
    backgroundColor: {
      default: 'transparent',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
    color: {
      default: 'var(--color-text-faint)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-text)' },
    },
    padding: 0,
    cursor: 'help',
    outlineWidth: { ':focus-visible': '2px' },
    outlineStyle: { ':focus-visible': 'solid' },
    outlineColor: { ':focus-visible': 'var(--color-focus)' },
    outlineOffset: { ':focus-visible': '2px' },
  },
  action: {
    display: 'inline-flex',
    flex: 'none',
    alignItems: 'center',
    justifyContent: 'center',
    width: '27px',
    height: '27px',
    borderWidth: 0,
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'transparent',
    cursor: { default: 'pointer', ':disabled': 'not-allowed' },
    opacity: { ':disabled': 0.46 },
    transitionProperty: 'background-color',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
    outlineWidth: { ':focus-visible': '2px' },
    outlineStyle: { ':focus-visible': 'solid' },
    outlineColor: { ':focus-visible': 'var(--color-focus)' },
    outlineOffset: { ':focus-visible': '2px' },
  },
  actionToneAction: {
    color: 'var(--color-action)',
    backgroundColor: { ':hover:not(:disabled)': 'var(--color-action-soft)' },
  },
  actionToneWarning: {
    color: 'var(--color-warning)',
    backgroundColor: { ':hover:not(:disabled)': 'var(--color-warning-bg)' },
  },
  actionReveal: {
    opacity: { default: 0, [noHover]: 1, [narrowRow]: 1 },
    transitionProperty: 'opacity, background-color',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
  },
  row: {
    display: 'grid',
    gridTemplateColumns: {
      default: '216px minmax(0, 1fr)',
      [narrowRow]: 'minmax(0, 1fr)',
    },
    alignItems: 'center',
    columnGap: 'var(--space-4)',
    rowGap: { default: null, [narrowRow]: 'var(--space-2)' },
    borderLeftWidth: '2px',
    borderLeftStyle: 'solid',
    borderLeftColor: 'transparent',
    paddingTop: '8px',
    paddingBottom: '8px',
    paddingInline: '12px 10px',
  },
  rowDivided: {
    borderBottomWidth: '1px',
    borderBottomStyle: 'dashed',
    borderBottomColor: 'var(--color-border-subtle)',
  },
  rowEditing: {
    borderLeftColor: 'var(--color-action)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
  },
  rowIdentity: {
    display: 'flex',
    alignItems: 'center',
    gap: '5px',
    minWidth: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
    lineHeight: 1.4,
  },
  rowIdentityEditing: {
    color: 'var(--color-text)',
  },
  rowCluster: {
    display: 'flex',
    minHeight: '28px',
    flexWrap: 'wrap',
    alignItems: 'center',
    minWidth: 0,
    gap: 'var(--space-3)',
  },
  rowValue: {
    minWidth: 0,
  },
  rowPlain: {
    color: 'var(--color-text)',
    fontSize: 'var(--text-body)',
    fontVariantNumeric: 'tabular-nums',
  },
  block: {
    display: 'grid',
    gap: 'var(--space-3)',
    borderLeftWidth: '2px',
    borderLeftStyle: 'solid',
    borderLeftColor: 'transparent',
    paddingLeft: '12px',
  },
  blockEditing: {
    borderLeftColor: 'var(--color-action)',
  },
  blockHeading: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 1fr) auto',
      [narrowBlock]: 'minmax(0, 1fr)',
    },
    alignItems: 'start',
    gap: 'var(--space-4)',
  },
  blockIdentity: {
    display: 'flex',
    alignItems: 'center',
    gap: '5px',
    minWidth: 0,
  },
  blockTitle: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
  },
  blockTitleEditing: {
    color: 'var(--color-text)',
  },
  blockMeta: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    justifyContent: { default: null, [narrowBlock]: 'flex-start' },
  },
  blockCount: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    fontVariantNumeric: 'tabular-nums',
    whiteSpace: 'nowrap',
  },
})

function HintButton({ label, help }: { label: string; help: string }) {
  return (
    <Tooltip content={help}>
      <IconButton
        label={`${label} · ${help}`}
        icon={<Icon icon={CircleHelp} size="xsm" />}
        variant="ghost"
        size="sm"
        type="button"
        {...stylex.props(styles.hint)}
      />
    </Tooltip>
  )
}

function ActionButton({
  actionLabel,
  label,
  overridden,
  disabled,
  reveal,
  onToggle,
}: {
  actionLabel: string
  label: string
  overridden: boolean
  disabled: boolean
  reveal: boolean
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
        {...stylex.props(
          styles.action,
          overridden ? styles.actionToneWarning : styles.actionToneAction,
          reveal && styles.actionReveal,
        )}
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

// Classic reveals the ghosted override affordance via `.row:hover .action` /
// `:focus-within` descendant selectors, which StyleX cannot express — the row
// tracks pointer hover and descendant focus in JS instead.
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
  const [rowActive, setRowActive] = useState(false)
  return (
    <Text as="div" type="inherit" display="block"
      xstyle={[styles.row, divided && styles.rowDivided, overridden && styles.rowEditing]}
      onMouseEnter={() => setRowActive(true)}
      onMouseLeave={() => setRowActive(false)}
      onFocus={() => setRowActive(true)}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
          setRowActive(false)
        }
      }}
    >
      <Text as="div" type="inherit" display="block" xstyle={[styles.rowIdentity, overridden && styles.rowIdentityEditing]}>
        <Text as="span" type="inherit">{label}</Text>
        {help !== undefined && <HintButton label={label} help={help} />}
      </Text>
      <Text as="div" type="inherit" display="block" xstyle={styles.rowCluster}>
        {(pendingRestore || locked) && (
          <Badge
            variant={locked ? 'neutral' : 'warning'}
            label={sourceLabel}
            icon={
              locked ? <Icon icon={CircleOff} size="xsm" /> : <Icon icon={CircleAlert} size="xsm" />
            }
          />
        )}
        <Text as="div" type="inherit" display="block" xstyle={styles.rowValue}>
          {overridden ? control : <Text as="span" type="inherit" xstyle={styles.rowPlain}>{value}</Text>}
        </Text>
        {!locked && (
          <ActionButton
            actionLabel={actionLabel}
            label={label}
            overridden={overridden}
            disabled={disabled}
            reveal={!overridden && !rowActive}
            onToggle={onToggle}
          />
        )}
      </Text>
    </Text>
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
    <article {...stylex.props(styles.block, overridden && styles.blockEditing)}>
      <VStack as="header" xstyle={styles.blockHeading}>
        <Text as="div" type="inherit" display="block" xstyle={styles.blockIdentity}>
          <strong {...stylex.props(styles.blockTitle, overridden && styles.blockTitleEditing)}>
            {title}
          </strong>
          {help !== undefined && <HintButton label={title} help={help} />}
        </Text>
        <Text as="div" type="inherit" display="block" xstyle={styles.blockMeta}>
          {meta !== undefined && <Text as="span" type="inherit" xstyle={styles.blockCount}>{meta}</Text>}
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
            reveal={false}
            onToggle={onToggle}
          />
        </Text>
      </VStack>
      {children}
    </article>
  )
}
