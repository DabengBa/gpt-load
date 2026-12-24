import * as stylex from '@stylexjs/stylex'
import { Button, Icon, Text } from '@astryxdesign/core'
import { TriangleAlert } from 'lucide-react'
import type { ReactNode } from 'react'

type SaveBarStatus = 'idle' | 'saved' | 'error' | 'indeterminate'

export interface StickySaveBarProps {
  dirty: boolean
  pending: boolean
  status?: SaveBarStatus
  error?: string
  errorActionLabel?: string
  errorPlacement?: 'inline' | 'floating'
  appearance?: 'default' | 'ledger'
  alwaysVisible?: boolean
  compactOnMobile?: boolean
  onErrorAction?: () => void
  statusContent?: ReactNode
  actions?: ReactNode
  xstyle?: stylex.StyleXStyles
}

const small = '@media (max-width: 480px)'
const ledgerNarrow = '@media (max-width: 800px)'

const styles = stylex.create({
  bar: {
    position: 'sticky',
    zIndex: 20, // --z-sticky (stylex requires a numeric literal)
    bottom: 0,
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(0, 1fr) auto',
      [small]: '1fr',
    },
    alignItems: 'center',
    gap: 'var(--space-3)',
    borderTopWidth: '1px',
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-control)',
    backgroundColor: 'var(--color-surface-raised)',
    boxShadow: 'var(--shadow-sheet)',
    paddingTop: 'var(--space-3)',
    paddingInline: 'var(--space-4)',
    paddingBottom: 'calc(var(--space-3) + env(safe-area-inset-bottom))',
  },
  barLedger: {
    bottom: { default: '12px', [ledgerNarrow]: '8px' },
    display: 'flex',
    minHeight: '58px',
    alignItems: { default: 'center', [ledgerNarrow]: 'stretch' },
    flexDirection: { default: 'row', [ledgerNarrow]: 'column' },
    justifyContent: 'space-between',
    gap: { default: '18px', [ledgerNarrow]: '6px' },
    marginTop: '48px',
    marginBottom: '8px',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'color-mix(in srgb, var(--color-surface-raised) 94%, transparent)',
    boxShadow: 'var(--shadow-overlay)',
    paddingTop: { default: '9px', [ledgerNarrow]: '6px' },
    paddingBottom: { default: '9px', [ledgerNarrow]: 'calc(6px + env(safe-area-inset-bottom))' },
    paddingInline: '14px',
    backdropFilter: 'blur(10px)',
  },
  barLedgerCompact: {
    position: { default: null, '@media (max-width: 680px)': 'static' },
    boxShadow: { default: null, '@media (max-width: 680px)': 'var(--shadow-sheet)' },
    flexDirection: { default: null, '@media (max-width: 680px)': 'row' },
    alignItems: { default: null, '@media (max-width: 680px)': 'center' },
    gap: { default: null, '@media (max-width: 680px)': 'var(--space-2)' },
    paddingInline: { default: null, '@media (max-width: 680px)': '8px' },
  },
  status: {
    minWidth: 0,
    margin: 0,
    color: 'var(--color-text-muted)',
    textWrap: 'pretty',
  },
  statusLedger: {
    display: 'flex',
    alignItems: 'center',
    gap: '9px',
    fontSize: { default: null, [ledgerNarrow]: 'var(--text-sm)' },
    '::before': {
      width: '7px',
      height: '7px',
      flex: 'none',
      borderRadius: 'var(--radius-full)',
      backgroundColor: 'var(--color-neutral-fg)',
      content: '""',
    },
  },

  statusLedgerDirty: { '::before': { backgroundColor: 'var(--color-warning)' } },
  statusLedgerSaving: { '::before': { backgroundColor: 'var(--color-action)' } },
  statusLedgerSaved: { '::before': { backgroundColor: 'var(--color-success)' } },
  statusLedgerError: { '::before': { backgroundColor: 'var(--color-danger)' } },
  statusLedgerIndeterminate: { '::before': { backgroundColor: 'var(--color-warning)' } },
  error: {
    minWidth: 0,
    margin: 0,
    gridColumn: '1 / -1',
    color: 'var(--color-danger)',
  },
  errorLedger: {
    flex: '1',
    fontSize: 'var(--text-sm)',
  },
  errorFloating: {
    position: 'absolute',
    zIndex: 1,
    bottom: 'calc(100% + var(--space-2))',
    left: 0,
    right: { default: 'auto', [ledgerNarrow]: 0 },
    display: 'flex',
    width: { default: 'max-content', [ledgerNarrow]: 'auto' },
    maxWidth: { default: '100%', [ledgerNarrow]: 'none' },
    alignItems: 'flex-start',
    gap: 'var(--space-2)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-feedback-danger-border)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-danger-bg)',
    boxShadow: 'var(--shadow-feedback)',
    paddingTop: '8px',
    paddingBottom: '8px',
    paddingInline: '10px',
    color: 'var(--color-danger)',
    lineHeight: 'var(--line-normal)',
    pointerEvents: 'auto',
  },
  actions: {
    display: 'flex',
    flexWrap: 'wrap',
    justifyContent: { default: 'flex-end', [small]: 'stretch' },
    gap: 'var(--space-2)',
  },
  actionsLedger: {
    flex: 'none',
    gap: '7px',
    display: { default: 'flex', [ledgerNarrow]: 'grid' },
    gridTemplateColumns: { default: null, [ledgerNarrow]: '1fr 1fr' },
  },
  actionsLedgerCompact: {
    display: { default: null, '@media (max-width: 680px)': 'grid' },
    gridTemplateColumns: { default: null, '@media (max-width: 680px)': 'repeat(3, max-content)' },
    gap: { default: null, '@media (max-width: 680px)': '4px' },
  },
})

const ledgerDotClass: Record<SaveBarStatus | 'saving' | 'dirty', stylex.StyleXStyles> = {
  idle: styles.statusLedger,
  dirty: styles.statusLedgerDirty,
  saving: styles.statusLedgerSaving,
  saved: styles.statusLedgerSaved,
  error: styles.statusLedgerError,
  indeterminate: styles.statusLedgerIndeterminate,
}

function resolveVisualState(
  status: SaveBarStatus,
  pending: boolean,
  dirty: boolean,
  error: string,
): SaveBarStatus | 'saving' | 'dirty' {
  if (status === 'indeterminate') return 'indeterminate'
  if (pending) return 'saving'
  if (status === 'error' || error !== '') return 'error'
  if (dirty) return 'dirty'
  if (status === 'saved') return 'saved'
  return 'idle'
}

function SaveBarError({
  error,
  placement,
  ledger,
  actionLabel,
  onAction,
}: {
  error: string
  placement: 'inline' | 'floating'
  ledger: boolean
  actionLabel: string
  onAction?: () => void
}) {
  if (error === '') return null
  return (
    <Text
      as="div"
      type="inherit"
      display="block"
      xstyle={[
        styles.error,
        ledger && styles.errorLedger,
        placement === 'floating' && styles.errorFloating,
      ]}
      role="alert"
    >
      {placement === 'floating' && <Icon icon={TriangleAlert} size="sm" />}
      <Text as="span" type="inherit">{error}</Text>
      {actionLabel !== '' && (
        <Button variant="ghost" size="sm" label={actionLabel} onClick={onAction} />
      )}
    </Text>
  )
}

export function StickySaveBar({
  dirty,
  pending,
  status = 'idle',
  error = '',
  errorActionLabel = '',
  errorPlacement = 'inline',
  appearance = 'default',
  alwaysVisible = false,
  compactOnMobile = false,
  onErrorAction,
  statusContent,
  actions,
  xstyle,
}: StickySaveBarProps) {
  const visible = alwaysVisible || dirty || pending || status !== 'idle' || error !== ''
  if (!visible) return null

  const ledger = appearance === 'ledger'
  const visualState = resolveVisualState(status, pending, dirty, error)

  return (
    <footer
      {...stylex.props(
        styles.bar,
        ledger && styles.barLedger,
        ledger && compactOnMobile && styles.barLedgerCompact,
        xstyle,
      )}
      data-status={visualState}
      aria-busy={pending || undefined}
    >
      <Text as="div" type="inherit" display="block"
        xstyle={[styles.status,
          ledger && styles.statusLedger,
          ledger && ledgerDotClass[visualState]]}
        aria-live="polite"
      >
        {statusContent}
      </Text>
      <SaveBarError
        error={error}
        placement={errorPlacement}
        ledger={ledger}
        actionLabel={errorActionLabel}
        onAction={onErrorAction}
      />
      <Text as="div" type="inherit" display="block"
        xstyle={[styles.actions,
          ledger && styles.actionsLedger,
          ledger && compactOnMobile && styles.actionsLedgerCompact]}
      >
        {actions}
      </Text>
    </footer>
  )
}
