import { Button, Dialog, DialogHeader, Layout, LayoutContent, LayoutFooter, TextInput, Icon, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { Check, Copy } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { useT } from '../app/i18n'
import { copyText } from '@shared/lib/clipboard'

const styles = stylex.create({
  control: {
    position: 'relative',
    display: 'inline-flex',
  },
  feedback: {
    position: 'absolute',
    zIndex: 80, // --z-popover (stylex requires a numeric literal)
    top: 'calc(100% + var(--space-1))',
    insetInlineEnd: 0,
    width: 'max-content',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-tag)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-text)',
    paddingBlock: 'var(--space-1)',
    paddingInline: 'var(--space-2)',
    boxShadow: 'var(--shadow-card)',
    fontSize: 'var(--text-label-xs)',
  },
  fallbackBody: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
  fallbackValue: {
    backgroundColor: 'var(--color-surface-sunken)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
  },
  fallbackSuccess: {
    color: 'var(--color-success)',
    fontSize: 'var(--text-sm)',
  },
  fallbackFailure: {
    color: 'var(--color-warning)',
    fontSize: 'var(--text-sm)',
  },
})

async function runCopyOperation(
  value: string,
  isCurrent: () => boolean,
  onCopied: (copied: boolean) => void,
  onFailure: () => void,
  onSettled: () => void,
): Promise<void> {
  try {
    const copied = await copyText(value, undefined, isCurrent)
    if (isCurrent()) onCopied(copied)
  } catch {
    if (isCurrent()) onFailure()
  } finally {
    if (isCurrent()) onSettled()
  }
}

/** Manual-copy fallback when the clipboard API can't write (insecure context). */
export function CopyFallbackDialog({
  value,
  onClose,
}: {
  value: string | undefined
  onClose: () => void
}) {
  const t = useT()
  const [pending, setPending] = useState(false)
  const [state, setState] = useState<'idle' | 'success' | 'failure'>('idle')
  const attemptRef = useRef(0)

  const close = () => {
    attemptRef.current += 1
    setPending(false)
    setState('idle')
    onClose()
  }

  const retry = async () => {
    if (value === undefined || pending) return
    const attempt = ++attemptRef.current
    setPending(true)
    setState('idle')
    await runCopyOperation(
      value,
      () => attemptRef.current === attempt,
      (copied) => setState(copied ? 'success' : 'failure'),
      () => setState('failure'),
      () => setPending(false),
    )
  }

  // Single-line inputs strip newlines; restore the real payload on select-all
  // copy so multiline values stay intact.
  const preserveMultilineCopy = (event: React.ClipboardEvent<HTMLInputElement>) => {
    if (value === undefined || !/[\r\n]/.test(value) || !event.clipboardData) return
    const input = event.currentTarget
    if (input.selectionStart !== 0 || input.selectionEnd !== input.value.length) return
    event.clipboardData.setData('text/plain', value)
    event.preventDefault()
  }

  return (
    <Dialog isOpen={value !== undefined} onOpenChange={(open) => !open && close()} width={420}>
      <Layout
        header={
          <DialogHeader
            title={t('common.copyFallback.title')}
            subtitle={t('common.copyFallback.description')}
            onOpenChange={(open) => !open && close()}
            hasDivider
          />
        }
        content={
          <LayoutContent isScrollable>
            <Text as="div" type="inherit" display="block" xstyle={styles.fallbackBody}>
              <TextInput
                label={t('common.copyFallback.valueLabel')}
                value={value ?? ''}
                isReadOnly
                autoComplete="off"
                hasSpellCheck={false}
                width="100%"
                controlXstyle={styles.fallbackValue}
                onCopy={preserveMultilineCopy}
              />
              {state === 'success' && (
                <Text as="p" display="block" xstyle={styles.fallbackSuccess} role="status">
                  {t('common.copied')}
                </Text>
              )}
              {state === 'failure' && (
                <Text as="p" display="block" xstyle={styles.fallbackFailure} role="alert">
                  {t('common.copyFallback.failed')}
                </Text>
              )}
            </Text>
          </LayoutContent>
        }
        footer={
          <LayoutFooter hasDivider>
            <Button variant="secondary" label={t('common.close')} onClick={close} />
            <Button label={t('common.copy')} isLoading={pending} onClick={() => void retry()} />
          </LayoutFooter>
        }
      />
    </Dialog>
  )
}

/**
 * Copy icon button with transient feedback — the React port of the classic
 * ui/CopyButton (44px touch target, 2s feedback window, clipboard fallback
 * dialog for non-secure contexts).
 */
export function CopyButton({
  value,
  label,
  successLabel,
  failureLabel,
  xstyle,
}: {
  value: string
  label: string
  successLabel: string
  failureLabel: string
  xstyle?: stylex.StyleXStyles
}) {
  const [state, setState] = useState<'idle' | 'success' | 'failure'>('idle')
  const [pending, setPending] = useState(false)
  const [fallbackText, setFallbackText] = useState<string | undefined>(undefined)
  const sequenceRef = useRef(0)
  const mountedRef = useRef(true)
  const timerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  useEffect(
    () => () => {
      mountedRef.current = false
      clearTimeout(timerRef.current)
    },
    [],
  )

  const copy = async (): Promise<void> => {
    if (pending) return
    const sequence = ++sequenceRef.current
    const isCurrent = () => mountedRef.current && sequenceRef.current === sequence
    setFallbackText(undefined)
    setState('idle')
    setPending(true)
    await runCopyOperation(
      value,
      isCurrent,
      (copied) => {
        if (copied) setState('success')
        else setFallbackText(value)
      },
      () => setState('failure'),
      () => setPending(false),
    )
    if (!isCurrent()) return
    clearTimeout(timerRef.current)
    timerRef.current = setTimeout(() => setState('idle'), 2000)
  }

  return (
    <Text as="span" type="inherit" xstyle={styles.control}>
      <Button
        variant="secondary"
        size="sm"
        isIconOnly
        label={label}
        icon={
          state === 'success' ? <Icon icon={Check} size="sm" /> : <Icon icon={Copy} size="sm" />
        }
        isLoading={pending}
        onClick={() => void copy()}
        xstyle={xstyle}
      />
      {state !== 'idle' && (
        <Text as="span" type="inherit"
          xstyle={styles.feedback}
          role="status"
          aria-live="polite"
          aria-atomic="true"
        >
          {state === 'success' ? successLabel : failureLabel}
        </Text>
      )}
      <CopyFallbackDialog value={fallbackText} onClose={() => setFallbackText(undefined)} />
    </Text>
  )
}
