import { clientConfiguration } from '@shared/domain/home/gateway-clients'

import type { GatewayActionsController } from '@shared/controllers/gateway-actions'
import type { GatewayClientID } from '@shared/domain/home/gateway-clients'

type CopyResult = 'success' | 'fallback' | 'cancelled'

export async function copyCodexConfiguration(
  copy: (value: string) => Promise<CopyResult>,
  controller: GatewayActionsController,
  maskedSnippet: string,
): Promise<void> {
  try {
    const result = await copy(maskedSnippet)
    if (result === 'success') controller.reportImmediate('configuration', 'success')
  } catch {
    controller.reportImmediate('configuration', 'failure')
  }
}

export async function buildAndCopyConfiguration(
  copy: (value: string) => Promise<CopyResult>,
  clientID: GatewayClientID,
  origin: string,
  key: string,
  ccSwitchTargetID: Parameters<typeof clientConfiguration>[3],
  ccSwitchModel: string,
  keyName: string,
  isCurrent: () => boolean,
): Promise<CopyResult | undefined> {
  let configuration: string | undefined
  try {
    configuration = clientConfiguration(
      clientID,
      origin,
      key,
      ccSwitchTargetID,
      ccSwitchModel,
      `GPT-Load · ${keyName}`,
    )
    if (!isCurrent()) return undefined
    return await copy(configuration)
  } finally {
    configuration = undefined
  }
}
