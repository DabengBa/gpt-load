import { Button, Link, Text } from '@astryxdesign/core'
import { VStack } from '@astryxdesign/core/VStack'
import { useLinkProps } from '@tanstack/react-router'
import type { SharedRouteQueryRaw } from '@shared/routing/route-query'
import * as stylex from '@stylexjs/stylex'
import { useId, useRef, useState } from 'react'

interface SectionNavItem {
  id: string
  label: string
  search: SharedRouteQueryRaw | true
  disabled?: boolean
}

export interface SectionNavProps {
  items: readonly SectionNavItem[]
  value: string
  label: string
  caption?: string
  appearance?: 'default' | 'ledger'
  onNavigate: (id: string) => void
  onSelect: (id: string) => void
}

const desktop = '@media (min-width: 768px)'
const ledgerNarrow = '@media (max-width: 860px)'

const styles = stylex.create({
  nav: {
    minWidth: 0,
    position: { [desktop]: 'sticky' },
    top: { [desktop]: 'calc(var(--topbar-height) + var(--space-4))' },
    alignSelf: { [desktop]: 'start' },
  },
  navLedger: {
    position: { default: 'sticky', [ledgerNarrow]: 'static' },
    top: '76px',
    alignSelf: 'start',
    maxWidth: { [ledgerNarrow]: '100%' },
  },
  mobile: {
    position: 'relative',
    display: { default: null, [desktop]: 'none' },
  },
  mobileLedger: {
    display: 'none',
  },
  toggle: {
    width: '100%',
    minHeight: 'var(--touch-target)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-text)',
    font: 'inherit',
    textAlign: 'left',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    paddingTop: 0,
    paddingBottom: 0,
    paddingInline: 'var(--space-3)',
    cursor: 'pointer',
  },
  options: {
    position: 'absolute',
    zIndex: 80, // --z-popover (stylex requires a numeric literal)
    top: 'calc(100% + var(--space-1))',
    right: 0,
    left: 0,
    display: 'grid',
    gap: 'var(--space-1)',
    margin: 0,
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-raised)',
    boxShadow: 'var(--shadow-overlay)',
    padding: 'var(--space-1)',
    listStyle: 'none',
  },
  optionButton: {
    width: '100%',
    minHeight: 'var(--touch-target)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'transparent',
    borderRadius: 'var(--radius-control)',
    color: 'var(--color-text)',
    font: 'inherit',
    textAlign: 'left',
    paddingTop: 0,
    paddingBottom: 0,
    paddingInline: 'var(--space-3)',
    cursor: 'pointer',
    backgroundColor: {
      default: 'var(--color-surface)',
      ':hover:not(:disabled)': 'var(--color-action-soft)',
    },
  },
  optionButtonCurrent: {
    backgroundColor: 'var(--color-action-soft)',
  },
  caption: {
    display: 'none',
  },
  captionLedger: {
    display: { default: 'block', [ledgerNarrow]: 'none' },
    marginBottom: '7px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    letterSpacing: '0.06em',
    textTransform: 'uppercase',
  },
  desktopList: {
    display: { default: 'none', [desktop]: 'grid' },
    margin: 0,
    borderLeftWidth: '1px',
    borderLeftStyle: 'solid',
    borderLeftColor: 'var(--color-border-subtle)',
    padding: 0,
    listStyle: 'none',
  },
  desktopListLedger: {
    display: { default: 'grid', [ledgerNarrow]: 'flex' },
    flexDirection: { [ledgerNarrow]: 'row' },
    gap: '3px',
    borderLeftWidth: 0,
    overflowX: { [ledgerNarrow]: 'auto' },
    borderBottomWidth: { [ledgerNarrow]: '1px' },
    borderBottomStyle: { [ledgerNarrow]: 'solid' },
    borderBottomColor: { [ledgerNarrow]: 'var(--color-border-subtle)' },
    paddingBottom: { [ledgerNarrow]: '7px' },
    scrollbarWidth: { [ledgerNarrow]: 'none' },
  },
  link: {
    display: 'flex',
    minHeight: 'var(--touch-target)',
    alignItems: 'center',
    borderLeftWidth: '2px',
    borderLeftStyle: 'solid',
    borderLeftColor: {
      default: 'transparent',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-action)' },
    },
    color: {
      default: 'var(--color-text-muted)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-text)' },
    },
    paddingInline: 'var(--space-3)',
    textDecoration: 'none',
  },
  linkCurrent: {
    borderLeftColor: 'var(--color-action)',
    color: 'var(--color-text)',
  },
  linkDisabled: {
    cursor: 'not-allowed',
    opacity: 0.55,
  },
  linkLedger: {
    minHeight: { default: '36px', [ledgerNarrow]: 'var(--touch-target)' },
    minWidth: { default: null, [ledgerNarrow]: 'max-content' },
    paddingTop: { default: '6px', [ledgerNarrow]: '7px' },
    paddingBottom: { default: '6px', [ledgerNarrow]: '7px' },
    paddingInline: { default: '11px 8px', [ledgerNarrow]: '10px' },
    fontSize: 'var(--text-meta)',
    backgroundColor: {
      default: null,
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
    borderBottomWidth: { default: null, [ledgerNarrow]: '2px' },
    borderBottomStyle: { default: null, [ledgerNarrow]: 'solid' },
    borderBottomColor: {
      default: null,
      [ledgerNarrow]: {
        default: 'transparent',
        '@media (hover: hover)': { default: null, ':hover': 'var(--color-action)' },
      },
    },
    borderLeftWidth: { default: null, [ledgerNarrow]: 0 },
  },
  linkLedgerCurrent: {
    backgroundColor: 'var(--color-surface-sunken)',
    borderLeftColor: 'var(--color-action)',
    color: 'var(--color-text)',
    borderBottomColor: {
      default: null,
      [ledgerNarrow]: 'var(--color-action)',
    },
  },
})

export function SectionNav({
  items,
  value,
  label,
  caption,
  appearance = 'default',
  onSelect,
  onNavigate,
}: SectionNavProps) {
  const [expanded, setExpanded] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const optionsId = `${useId()}-options`
  const current = items.find((item) => item.id === value) ?? items[0]
  const ledger = appearance === 'ledger'

  function select(id: string): void {
    onSelect(id)
    setExpanded(false)
  }

  return (
    <VStack
      as="nav"
      xstyle={
        (ledger ? [styles.nav, styles.navLedger] : styles.nav) as unknown as stylex.StyleXStyles
      }
      aria-label={label}
    >
      <Text as="div" type="inherit" display="block" xstyle={[styles.mobile, ledger && styles.mobileLedger]}>
        <Button
          ref={triggerRef}
          variant="ghost"
          label={current?.label ?? label}
          xstyle={styles.toggle}
          type="button"
          aria-expanded={expanded}
          aria-controls={optionsId}
          onClick={() => setExpanded((open) => !open)}
        >
          <Text as="span" type="inherit">{current?.label}</Text>
          <Text as="span" type="inherit" aria-hidden="true">⌄</Text>
        </Button>
        {expanded && (
          <VStack as="ul" xstyle={styles.options} id={optionsId}>
            {items.map((item) => (
              <VStack as="li" key={item.id}>
                <Button
                  variant="ghost"
                  label={item.label}
                  xstyle={[styles.optionButton, item.id === value && styles.optionButtonCurrent]}
                  type="button"
                  aria-current={item.id === value ? 'page' : undefined}
                  isDisabled={item.disabled}
                  onClick={() => {
                    select(item.id)
                    triggerRef.current?.focus({ preventScroll: true })
                  }}
                />
              </VStack>
            ))}
          </VStack>
        )}
      </Text>

      {caption !== undefined && (
        <Text as="span" type="inherit" xstyle={[styles.caption, ledger && styles.captionLedger]}>{caption}</Text>
      )}
      <VStack
        as="ul"
        xstyle={
          (ledger
            ? [styles.desktopList, styles.desktopListLedger]
            : styles.desktopList) as stylex.StyleXStyles
        }
      >
        {items.map((item) => {
          const isCurrent = item.id === value
          return (
            <VStack as="li" key={item.id}>
              <SectionLink
                item={item}
                ledger={ledger}
                isCurrent={isCurrent}
                onNavigate={onNavigate}
              />
            </VStack>
          )
        })}
      </VStack>
    </VStack>
  )
}

function SectionLink({
  item,
  ledger,
  isCurrent,
  onNavigate,
}: {
  item: SectionNavItem
  ledger: boolean
  isCurrent: boolean
  onNavigate: (id: string) => void
}) {
  const link = useLinkProps({
    to: '.',
    search: item.search,
    resetScroll: false,
    disabled: item.disabled,
    onClick(event) {
      if (
        item.disabled ||
        event.button !== 0 ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey
      )
        return
      onNavigate(item.id)
    },
  })
  return (
    <Link
      {...(link as Record<string, unknown>)}
      role={item.disabled === true ? 'link' : undefined}
      xstyle={[
        styles.link,
        ledger && styles.linkLedger,
        isCurrent && !ledger && styles.linkCurrent,
        isCurrent && ledger && styles.linkLedgerCurrent,
        item.disabled === true && styles.linkDisabled,
      ]}
      aria-current={isCurrent ? 'location' : undefined}
    >
      {item.label}
    </Link>
  )
}
