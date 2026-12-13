import { revealCredential } from '@shared/control/resources/credentials'
import type { ApiClient } from '@shared/http/client'
import type { RequestLogDetailDto } from '@shared/control/resources/request-logs'

export async function revealCredentialCopyValue(
  apiClient: ApiClient,
  record: RequestLogDetailDto,
  controllers: Set<AbortController>,
): Promise<string> {
  if (record.group_id === null || record.credential_id === null) return ''
  const controller = new AbortController()
  controllers.add(controller)
  try {
    const result = await revealCredential(
      apiClient,
      record.group_id,
      record.credential_id,
      controller.signal,
    )
    const values = Object.values(result.credential)
    return values.length === 1 ? values[0] : JSON.stringify(result.credential)
  } finally {
    controllers.delete(controller)
  }
}
