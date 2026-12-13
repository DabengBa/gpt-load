import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useReducer, useState } from 'react'

import type { SettingsResource } from '@shared/control/resources/settings'
import {
  createSettingsDraftController,
  type SettingsDraftController,
} from '@shared/controllers/settings-draft'
import type { ApiClient } from '@shared/http/client'

function snapshot(controller: SettingsDraftController) {
  return {
    controller,
    base: controller.getBase(),
    draft: controller.getDraft(),
    patch: controller.getPatch(),
    pending: controller.isPending(),
    failed: controller.hasFailed(),
    operationLocked: controller.isOperationLocked(),
    savedAt: controller.getSavedAt(),
    dirty: controller.isDirty(),
    valid: controller.isValid(),
  }
}

export function useSettingsDraftController(options: {
  client: ApiClient
  resource: SettingsResource | null
  locale: string
}) {
  const queryClient = useQueryClient()

  const [controller] = useState(() =>
    createSettingsDraftController({
      client: options.client,
      queryClient,
      locale: options.locale,
    }),
  )
  // `locale` feeds only the query key at save/cache time — a post-commit push
  // keeps it current without capturing a ref.
  useEffect(() => controller.setLocale(options.locale), [controller, options.locale])

  // Read mutable controller values on notification, not through memoized render getters.
  const [state, refresh] = useReducer(() => snapshot(controller), controller, snapshot)
  useEffect(() => controller.subscribe(refresh), [controller])
  useEffect(() => controller.setResource(options.resource), [controller, options.resource])
  useEffect(() => () => controller.dispose(), [controller])

  return state
}
