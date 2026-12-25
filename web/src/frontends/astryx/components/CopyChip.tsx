import { Badge, Button, HStack, Icon, Text } from '@astryxdesign/core'
import { Copy } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { useClipboardCopy } from '@app/app/use-clipboard-copy'

/**
 * Masked-value copy chip — the Astryx counterpart of classic CopyChip with
 * layout="trailing". `resolveValue` (reveal) runs on copy, never on render;
 * the revealed secret lives only inside the copy hook's transient state.
 */
export function CopyChip({
  value,
  label,
  successLabel,
  failureLabel,
  resolveValue,
}: {
  value: string
  label: string
  successLabel: string
  failureLabel: string
  resolveValue?: () => string | Promise<string>
}) {
  const { copy, pending, reset, dialog } = useClipboardCopy()
  const [state, setState] = useState<'idle' | 'success' | 'failure'>('idle')
  const timerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  // Classic watches props.value and drops feedback/fallback state — the
  // collection re-keys the chip per record so this is mainly rotation reuse.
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
      const result = await copy(resolveValue ?? value)
      if (result === 'cancelled') return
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
        label={label}
        variant="secondary"
        size="sm"
        type="button"
        aria-busy={pending}
        isDisabled={pending}
        endContent={<Icon icon={Copy} size="sm" />}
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
