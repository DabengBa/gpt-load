import { Badge, Button, HStack, Icon, Text } from '@astryxdesign/core'
import { Copy } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { useT } from '../../app/i18n'
import { useClipboardCopy } from '../../app/use-clipboard-copy'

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
    <HStack as="span" align="center" gap={1.5}>
      <Button
        variant="ghost"
        size="sm"
        label={label}
        icon={layout === 'leading' ? <Icon icon={Copy} size="sm" /> : undefined}
        endContent={layout === 'trailing' ? <Icon icon={Copy} size="sm" /> : undefined}
        data-state={state}
        aria-label={label}
        aria-busy={pending}
        isDisabled={pending}
        onClick={() => void copyValue()}
      >
        <Text as="span" type="code" maxLines={1}>
          {value}
        </Text>
      </Button>
      {state !== 'idle' && (
        <Badge
          variant={state === 'success' ? 'success' : 'error'}
          label={state === 'success' ? successLabel : failureLabel}
          role="status"
          aria-live="polite"
          aria-atomic="true"
        />
      )}
      {dialog}
    </HStack>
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
  onViewLog: (logId: string) => void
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
      <Button
        variant="ghost"
        size="sm"
        label={t('monitor.modelProbe.viewLog')}
        onClick={() => onViewLog(logId)}
      />
    </>
  )
}
