import { withCleanup } from './async-cleanup'
import { useEffect, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { accessKeyResources, updateAccessKey } from '@shared/control/resources/access-keys'
import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import type { AccessKeyDto } from '@shared/control/types'
import { RequestCancelledError } from '@shared/http/errors'
import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'

export function useAccessKeyStatus() {
  const t = useT()
  const { apiClient, toast } = useAppServices()
  const queryClient = useQueryClient()
  const [pendingStatusIDs, setPendingStatusIDs] = useState<ReadonlySet<number>>(new Set())
  const statusControllersRef = useRef(new Map<number, AbortController>())
  const mountedRef = useRef(true)

  useEffect(() => {
    const controllers = statusControllersRef.current
    return () => {
      mountedRef.current = false
      for (const controller of controllers.values()) controller.abort()
      controllers.clear()
    }
  }, [])

  async function toggleStatus(accessKey: AccessKeyDto): Promise<void> {
    const statusControllers = statusControllersRef.current
    if (statusControllers.has(accessKey.id)) return
    const status = accessKey.status === 'active' ? 'disabled' : 'active'
    const controller = new AbortController()
    statusControllers.set(accessKey.id, controller)
    setPendingStatusIDs((previous) => new Set(previous).add(accessKey.id))
    await withCleanup(
      async () => {
        try {
          await updateAccessKey(apiClient, accessKey.id, { status }, controller.signal)
        } catch (error: unknown) {
          if (!(error instanceof RequestCancelledError) && mountedRef.current) {
            toast.show({ message: t('accessKeys.actions.updateFailed'), tone: 'danger' })
          }
          return
        }
        if (!mountedRef.current) return
        try {
          await applyInvalidationPlan(queryClient, mutationInvalidationPlans.accessKey.update)
        } catch {
          void queryClient.invalidateQueries({ queryKey: accessKeyResources.collection.queryKey })
        }
        if (!mountedRef.current) return
        toast.show({
          message: t(
            status === 'active' ? 'accessKeys.toast.enabled' : 'accessKeys.toast.disabled',
            {
              name: accessKey.name,
            },
          ),
        })
      },
      () => {
        if (statusControllers.get(accessKey.id) === controller) {
          statusControllers.delete(accessKey.id)
          setPendingStatusIDs((previous) => {
            const next = new Set(previous)
            next.delete(accessKey.id)
            return next
          })
        }
      },
    )
  }

  return { pendingStatusIDs, toggleStatus }
}
