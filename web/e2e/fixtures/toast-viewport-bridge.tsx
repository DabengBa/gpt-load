import { Button } from '@astryxdesign/core/Button'
import { useState } from 'react'
import { createRoot } from 'react-dom/client'

import { createToastController } from '../../src/shared/controllers/toast'
import { ToastHost } from '../../src/frontends/astryx/app/ToastHost'
import { AppServicesProvider, type AppServices } from '../../src/frontends/astryx/app/services'

function Fixture() {
  const [controller] = useState(() =>
    createToastController({
      setTimer: (callback, duration) => window.setTimeout(callback, duration),
      clearTimer: (timer) => window.clearTimeout(timer),
    }),
  )
  const services = { toast: controller } as unknown as AppServices
  return (
    <AppServicesProvider value={services}>
      <Button
        type="button"
        label="Show info toast"
        onClick={() => controller.show({ message: 'Saved info toast', duration: 20_000 })}
      />
      <Button
        type="button"
        label="Show error toast"
        onClick={() =>
          controller.show({ message: 'Failed error toast', tone: 'danger', duration: 5_000 })
        }
      />
      <Button
        type="button"
        label="Show auto toast"
        onClick={() => controller.show({ message: 'Auto hiding toast', duration: 400 })}
      />
      <ToastHost />
    </AppServicesProvider>
  )
}

createRoot(document.getElementById('root')!).render(<Fixture />)
