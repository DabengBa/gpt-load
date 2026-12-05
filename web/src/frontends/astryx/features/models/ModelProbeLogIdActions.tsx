import * as stylex from '@stylexjs/stylex'
import { Copy } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { useT } from '../../app/i18n'
import { useClipboardCopy } from '../../app/use-clipboard-copy'
import { styles } from './model-probe-dialog-styles'

type CopyChipState = 'idle' | 'success' | 'failure'

/**
 * Classic ui/CopyChip (leading/trailing icon layouts): a borderless mono
 * button that copies `value`, shows a 2s status bubble, and falls back to the
 * manual-copy dialog when the clipboard API is unavailable.
 */
function LogIdCopyChip({
  value,
  label,
  successLabel,
  failureLabel,
  layout = 'leading',
}: {
  value: string
  label: string
  successLabel: string
  failureLabel: string
  layout?: 'leading' | 'trailing'
}) {
  const { copy, pending, reset, dialog } = useClipboardCopy()
  const [state, setState] = useState<CopyChipState>('idle')
  const timerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  // Classic watch(props.value, flush: 'sync'): value churn drops pending
  // feedback and any open fallback — render-time adjustment, not an effect.
  const [lastValue, setLastValue] = useState(value)
  if (lastValue !== value) {
    setLastValue(value)
    reset()
    setState('idle')
  }

  useEffect(
    () => () => {
      clearTimeout(timerRef.current)
    },
    [],
  )

  const copyValue = async (): Promise<void> => {
    if (pending) return
    setState('idle')
    try {
      const result = await copy(value)
      if (result === 'cancelled') return
      // 'fallback' leaves the chip idle: the fallback dialog owns the flow.
      setState(result === 'success' ? 'success' : 'idle')
    } catch {
      setState('failure')
    }
    clearTimeout(timerRef.current)
    timerRef.current = setTimeout(() => setState('idle'), 2_000)
  }

  return (
    <span {...stylex.props(styles.copyChipWrap)}>
      <button
        type="button"
        {...stylex.props(
          styles.copyChip,
          state === 'success' && styles.copyChipSuccess,
          state === 'failure' && styles.copyChipFailure,
        )}
        data-state={state}
        aria-label={label}
        aria-busy={pending}
        disabled={pending}
        onClick={() => void copyValue()}
      >
        {layout === 'leading' && <Copy size={14} aria-hidden="true" />}
        <span {...stylex.props(styles.copyChipValue)}>{value}</span>
        {layout === 'trailing' && <Copy size={14} aria-hidden="true" />}
      </button>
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

/** Log-id cluster: copy chip + "View log" link, shared by both result layouts. */
export function LogIdActions({
  logId,
  layout,
  onViewLog,
}: {
  logId: string
  layout?: 'leading' | 'trailing'
  onViewLog(logId: string): void
}) {
  const t = useT()
  return (
    <>
      <LogIdCopyChip
        value={logId}
        layout={layout}
        label={t('monitor.modelProbe.fields.logId')}
        successLabel={t('common.copied')}
        failureLabel={t('common.copyFailed')}
      />
      <button type="button" {...stylex.props(styles.linkButton)} onClick={() => onViewLog(logId)}>
        {t('monitor.modelProbe.viewLog')}
      </button>
    </>
  )
}
