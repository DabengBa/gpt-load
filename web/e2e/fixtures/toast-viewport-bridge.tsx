import { useRef } from 'react'
import { createRoot } from 'react-dom/client'

import { createToastController } from '../../src/shared/controllers/toast'
import { ToastHost } from '../../src/frontends/astryx/app/ToastHost'
import { AppServicesProvider, type AppServices } from '../../src/frontends/astryx/app/services'

function Fixture() {
  const controllerRef = useRef(
    createToastController({
      setTimer: (callback, duration) => window.setTimeout(callback, duration),
      clearTimer: (timer) => window.clearTimeout(timer),
    }),
  )
  const controller = controllerRef.current
  const services = { toast: controller } as unknown as AppServices
  return (
    <AppServicesProvider value={services}>
      <button
        type="button"
        onClick={() => controller.show({ message: 'Saved info toast', duration: 20_000 })}
      >
        Show info toast
      </button>
      <button
        type="button"
        onClick={() =>
          controller.show({ message: 'Failed error toast', tone: 'danger', duration: 5_000 })
        }
      >
        Show error toast
      </button>
      <button
        type="button"
        onClick={() => controller.show({ message: 'Auto hiding toast', duration: 400 })}
      >
        Show auto toast
      </button>
      <ToastHost />
    </AppServicesProvider>
  )
}

createRoot(document.getElementById('root')!).render(<Fixture />)
