import {
  Drawer,
  DrawerHeader,
  Layout,
  LayoutContent,
  LayoutFooter,
  Text,
  VStack,
} from '@astryxdesign/core'
import { useEffect, useRef, type ReactNode } from 'react'

// Drawer surface scale. Complex drawers (log detail, access-key edit, model
// upstream price editing) opt into the wide surface through `width`; simple
// pickers stay on the compact default.
const COMPACT_WIDTH = 'min(92vw, 520px)'
const COMPLEX_WIDTH = 'min(92vw, 640px)'

export interface DetailPanelProps {
  isOpen: boolean
  onOpenChange: (isOpen: boolean) => void
  /** DrawerHeader title; also names the drawer via aria-label. */
  title: string
  /** Optional subtitle rendered under the title (classic drawer description). */
  subtitle?: string
  /**
   * Optional content rendered at the trailing edge of the header, before the
   * close button (the classic drawer's #title-adornment slot).
   */
  titleAdornment?: ReactNode
  /** Optional non-interactive context rendered directly below the header. */
  contextNotice?: ReactNode
  /**
   * Mirrors the classic `dismissible`: false blocks Escape, scrim clicks, and
   * the close button. Defaults to true.
   */
  dismissible?: boolean
  /**
   * Preferred drawer surface width. Complex drawers (log detail, access-key
   * edit, model price editing) pass 'wide' for the 640px surface; the default
   * 'compact' keeps the 520px picker surface.
   */
  width?: 'compact' | 'wide'
  footer?: ReactNode
  children: ReactNode
}

export function DetailPanel({
  isOpen,
  onOpenChange,
  title,
  subtitle,
  titleAdornment,
  contextNotice,
  dismissible = true,
  width = 'compact',
  footer,
  children,
}: DetailPanelProps) {
  const surfaceWidth = width === 'wide' ? COMPLEX_WIDTH : COMPACT_WIDTH
  const dialogRef = useRef<HTMLDialogElement | null>(null)

  const containKeyDown = (event: React.KeyboardEvent<HTMLDialogElement>) => {
    if (event.key === 'Escape' && dismissible) {
      event.preventDefault()
      onOpenChange(false)
      return
    }
    if (event.key !== 'Tab') return
    const dialog = event.currentTarget
    if (!dialog.open) return
    const tabbables = dialog.querySelectorAll<HTMLElement>(
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
    )
    if (tabbables.length === 0) return
    const first = tabbables[0]
    const last = tabbables[tabbables.length - 1]
    const active = document.activeElement
    if (event.shiftKey ? active === first : active === last) {
      event.preventDefault()
      ;(event.shiftKey ? last : first).focus()
    }
  }

  useEffect(() => {
    if (!isOpen) return
    const contain = (event: FocusEvent) => {
      const dialog = dialogRef.current
      const target = event.target
      if (!dialog?.open || !(target instanceof Node) || dialog.contains(target)) {
        return
      }
      if (target instanceof Element && target.closest('dialog, [popover]')) {
        return
      }
      const anchor = dialog.querySelector<HTMLElement>('[data-autofocus]') ?? dialog
      anchor.focus()
    }
    document.addEventListener('focusin', contain)
    return () => document.removeEventListener('focusin', contain)
  }, [isOpen])

  return (
    <Drawer
      ref={dialogRef}
      isOpen={isOpen}
      onKeyDown={containKeyDown}
      purpose={dismissible ? 'info' : 'required'}
      onOpenChange={dismissible ? onOpenChange : () => {}}
      side="end"
      width={surfaceWidth}
      label={title}
      experimental={{ isFullWidthOnMobile: true }}
      data-detail-panel=""
    >
      <Layout
        height="fill"
        header={
          <DrawerHeader
            title={
              <Text as="span" type="inherit" maxLines={1}>
                {title}
              </Text>
            }
            subtitle={subtitle}
            endContent={titleAdornment}
            onOpenChange={dismissible ? onOpenChange : undefined}
            hasDivider
          />
        }
        content={
          <LayoutContent isScrollable tabIndex={-1}>
            {contextNotice !== undefined && contextNotice !== null ? (
              <VStack
                data-detail-panel-context-notice=""
                tabIndex={-1}
                paddingBlockEnd={3}
                maxWidth="100%"
              >
                {contextNotice}
              </VStack>
            ) : null}
            {children}
          </LayoutContent>
        }
        footer={footer !== undefined ? <LayoutFooter hasDivider>{footer}</LayoutFooter> : undefined}
      />
    </Drawer>
  )
}
