import { useEffect, useRef } from 'react'

import type { GroupEditorState } from '../editor-handles'

/**
 * Classic `watch([dirty, mutationPending, error, savedFeedback, valid])`:
 * report the aggregate settings-editor state to the host's save bar. Kept as
 * a focused hook so the callback is notified after commit without forcing the
 * parent's inline setter into the effect dependencies (which would re-fire on
 * every parent render).
 */
export function useGroupSettingsEditorReport(
  onStateChange: (state: GroupEditorState) => void,
  state: {
    dirty: boolean
    reviewing: boolean
    pending: boolean
    error: string
    saved: boolean
    valid: boolean
    invalidRecovery: boolean
    channelId: string | undefined
  },
): void {
  const onStateChangeRef = useRef(onStateChange)
  useEffect(() => {
    onStateChangeRef.current = onStateChange
  })

  const { dirty, reviewing, pending, error, saved, valid, invalidRecovery, channelId } = state
  useEffect(() => {
    onStateChangeRef.current({
      dirty: dirty || reviewing,
      pending,
      error,
      saved,
      invalid: !valid || invalidRecovery,
      channelId,
    })
  }, [dirty, reviewing, pending, error, saved, valid, invalidRecovery, channelId])
}
