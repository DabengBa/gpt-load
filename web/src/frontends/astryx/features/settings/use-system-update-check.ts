import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useAppServices } from '../../app/services'
import { controlQueryKeys } from '@shared/control/query-keys'
import {
  getSystemUpdate,
  systemUpdateQueryOptions,
  type ReleaseUpdateDto,
} from '@shared/control/resources/system-update'
import { RequestCancelledError } from '@shared/http/errors'
import { withCleanup } from './async-cleanup'

type UpdateCheckState =
  | { kind: 'checking' }
  | { kind: 'latest' }
  | { kind: 'available'; update: ReleaseUpdateDto }
  | { kind: 'failed' }

export function useSystemUpdateCheck() {
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const updateQuery = useQuery(systemUpdateQueryOptions(apiClient))

  const [manualUpdateCheck, setManualUpdateCheck] = useState<UpdateCheckState | null>(null)
  const [updateCheckPending, setUpdateCheckPending] = useState(false)
  const updateCheck: UpdateCheckState | null =
    manualUpdateCheck ??
    (updateQuery.data?.update ? { kind: 'available', update: updateQuery.data.update } : null)
  const updateCheckTone =
    updateCheck?.kind === 'latest'
      ? 'success'
      : updateCheck?.kind === 'available'
        ? 'warning'
        : updateCheck?.kind === 'failed'
          ? 'danger'
          : 'info'

  const checkForUpdate = async (): Promise<void> => {
    if (updateCheckPending) return
    const previousCheck = updateCheck
    setUpdateCheckPending(true)
    setManualUpdateCheck({ kind: 'checking' })
    await withCleanup(
      async () => {
        try {
          const result = await getSystemUpdate(apiClient, undefined, true)
          queryClient.setQueryData(controlQueryKeys.systemUpdate(), result)
          setManualUpdateCheck(
            result.update ? { kind: 'available', update: result.update } : { kind: 'latest' },
          )
        } catch (error) {
          if (error instanceof RequestCancelledError) {
            setManualUpdateCheck(previousCheck)
            return
          }
          setManualUpdateCheck(previousCheck ?? { kind: 'failed' })
        }
      },
      () => {
        setUpdateCheckPending(false)
      },
    )
  }

  return { updateCheck, updateCheckPending, updateCheckTone, checkForUpdate }
}
