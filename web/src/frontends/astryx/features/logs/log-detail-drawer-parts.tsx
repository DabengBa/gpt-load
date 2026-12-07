import * as stylex from '@stylexjs/stylex'
import { Button, Tooltip } from '@astryxdesign/core'
import { Copy } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'

import type {
  RequestLogAttemptDto,
  RequestLogFeedbackStatus,
  RequestLogStatus,
} from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'
import { formatISOInstant, formatLocalInstantWithSeconds } from '@shared/lib/format'

import { useT } from '../../app/i18n'
import { useClipboardCopy } from '../../app/use-clipboard-copy'
import { styles, type StatusTone } from './log-detail-drawer.styles'

export function LogInstant({ instant }: { instant: number }) {
  const dateTime = formatISOInstant(instant)
  if (dateTime === undefined) {
    return <span {...stylex.props(styles.invalidInstant)}>{String(instant)}</span>
  }
  return <time dateTime={dateTime}>{formatLocalInstantWithSeconds(instant)}</time>
}

/**
 * Classic OverflowTooltip: the tooltip only exists while the trigger actually
 * clips its content; a clipping trigger becomes tabbable so keyboard users can
 * reach the full text.
 */
export function OverflowTip({
  content,
  xstyle,
  children,
}: {
  content: string
  xstyle?: stylex.StyleXStyles
  children: ReactNode
}) {
  const [element, setElement] = useState<HTMLElement | null>(null)
  const [overflowing, setOverflowing] = useState(false)

  useEffect(() => {
    if (element === null) return
    const update = (): void => {
      // The classic falls back to the trigger's own text when `content` is
      // empty; every caller here passes content, but keep the guard identical.
      const effective = content !== '' ? content : (element.textContent?.trim() ?? '')
      setOverflowing(
        effective.length > 0 &&
          (element.scrollWidth > element.clientWidth + 1 ||
            element.scrollHeight > element.clientHeight + 1),
      )
    }
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(update) : undefined
    observer?.observe(element)
    const fallbackFrame = observer === undefined ? requestAnimationFrame(update) : undefined
    return () => {
      observer?.disconnect()
      if (fallbackFrame !== undefined) cancelAnimationFrame(fallbackFrame)
    }
  }, [element, content])

  return (
    <Tooltip content={content} isEnabled={overflowing} placement="above">
      <code ref={setElement} tabIndex={overflowing ? 0 : undefined} {...stylex.props(xstyle)}>
        {children}
      </code>
    </Tooltip>
  )
}

/**
 * Classic CopyChip layout="icon": masked values copy directly while
 * `resolveValue` (only wired for api_key channels) fetches the real credential
 * first — the chip never displays the revealed secret.
 */
export function CredentialCopyChip({
  value,
  label,
  successLabel,
  failureLabel,
  resolveValue,
  xstyle,
}: {
  value: string
  label: string
  successLabel: string
  failureLabel: string
  resolveValue?: () => string | Promise<string>
  xstyle?: stylex.StyleXStyles
}) {
  const { copy, pending, dialog } = useClipboardCopy()
  const [state, setState] = useState<'idle' | 'success' | 'failure'>('idle')
  const timerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  useEffect(
    () => () => {
      if (timerRef.current !== undefined) clearTimeout(timerRef.current)
    },
    [],
  )

  const copyValue = async (): Promise<void> => {
    if (pending) return
    setState('idle')
    try {
      const result = await copy(resolveValue ?? value)
      if (result === 'cancelled') return
      setState(result === 'success' ? 'success' : 'idle')
    } catch {
      setState('failure')
    }
    if (timerRef.current !== undefined) clearTimeout(timerRef.current)
    timerRef.current = setTimeout(() => setState('idle'), 2_000)
  }

  return (
    <span {...stylex.props(styles.copyChipWrap)}>
      <Button
        variant="ghost"
        size="sm"
        isIconOnly
        label={label}
        icon={<Copy size={14} aria-hidden="true" />}
        xstyle={[
          styles.copyChip,
          styles.copyChipIcon,
          state === 'success' && styles.copyChipSuccess,
          state === 'failure' && styles.copyChipFailure,
          xstyle,
        ]}
        data-state={state}
        aria-label={label}
        aria-busy={pending}
        isDisabled={pending}
        onClick={() => void copyValue()}
      />
      {state !== 'idle' && (
        <span
          {...stylex.props(
            styles.copyChipFeedback,
            state === 'failure' && styles.copyChipFeedbackFailure,
          )}
          role="status"
          aria-live="polite"
          aria-atomic="true"
        >
          {state === 'success' ? successLabel : failureLabel}
        </span>
      )}
      {dialog}
    </span>
  )
}

export function logTranslator(
  t: (id: MessageId, values?: Record<string, string | number>) => string,
) {
  return (key: string, named?: Record<string, string | number>) => t(key as MessageId, named)
}

export function statusTone(status: RequestLogStatus): StatusTone {
  if (status === 'success') return 'success'
  if (status === 'error') return 'danger'
  if (status === 'incomplete') return 'warning'
  return 'neutral'
}

export function attemptTone(attempt: RequestLogAttemptDto): 'success' | 'danger' | 'warning' {
  if (attempt.failure_category === 'ok') return 'success'
  return attempt.will_retry ? 'warning' : 'danger'
}

export function timingTone(status: RequestLogFeedbackStatus | null) {
  if (status === 'slow') return styles.timingSlow
  if (status === 'faulty') return styles.timingFaulty
  return null
}

export function errorMessageNeedsDisclosure(message: string): boolean {
  return message.length > 240
}

export function ErrorMessageToggle({
  expanded,
  onClick,
}: {
  expanded: boolean
  onClick: () => void
}) {
  const t = useT()
  return (
    <Button
      variant="ghost"
      size="sm"
      xstyle={[styles.linkToggle, styles.errorMessageToggle]}
      aria-expanded={expanded}
      onClick={onClick}
      label={
        expanded
          ? t('monitor.logs.drawer.collapseErrorMessage')
          : t('monitor.logs.drawer.expandErrorMessage')
      }
    />
  )
}
