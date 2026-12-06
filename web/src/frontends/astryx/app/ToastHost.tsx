import { ToastViewport, useToast } from '@astryxdesign/core/Toast'
import { useEffect, useRef, useSyncExternalStore } from 'react'

import { useAppServices } from './services'

// ToastViewport owns live-region announcements, F6 focus handoff, manual
// dismiss, and safe placement. The shared controller remains the single
// message/timer bus: this component only bridges its current value into the
// viewport and mirrors viewport dismissals back to the bus.
function ToastBridge() {
  const { toast } = useAppServices()
  const current = useSyncExternalStore(toast.subscribe, toast.getCurrent)
  const showToast = useToast()
  const active = useRef<{ id: number; dismiss: () => void } | null>(null)

  useEffect(() => {
    if (current === null) {
      const previous = active.current
      active.current = null
      previous?.dismiss()
      return
    }

    if (active.current?.id === current.id) return
    const dismiss = showToast({
      body: current.message,
      type: current.tone === 'danger' ? 'error' : 'info',
      isAutoHide: false,
      uniqueID: 'gpt-load-shared-toast',
      collisionBehavior: 'overwrite',
      onHide: () => {
        if (toast.getCurrent()?.id !== current.id) return
        active.current = null
        toast.dismiss()
      },
    })
    active.current = { id: current.id, dismiss }
  }, [current, showToast, toast])

  return null
}

export function ToastHost() {
  return (
    <ToastViewport maxVisible={1}>
      <ToastBridge />
    </ToastViewport>
  )
}
