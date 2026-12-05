import { useEffect, useRef } from 'react'

import type { GroupEditorState } from '../editor-handles'

export function useGroupModelEditorReport(
  onStateChange: (state: GroupEditorState) => void,
  state: {
    dirty: boolean
    pending: boolean
    error: string
    saved: boolean
    invalid: boolean
    invalidRowCount: number
  },
): void {
  const onStateChangeRef = useRef(onStateChange)
  useEffect(() => {
    onStateChangeRef.current = onStateChange
  })
  const { dirty, pending, error, saved, invalid, invalidRowCount } = state
  useEffect(() => {
    onStateChangeRef.current({ dirty, pending, error, saved, invalid, invalidRowCount })
  }, [dirty, pending, error, saved, invalid, invalidRowCount])
}
