import { useState, type Dispatch, type SetStateAction } from 'react'
import type { ChannelDto } from '@shared/control/resources/channels'
import type { CredentialValidationData } from '@shared/control/resources/groups'
import type { ImportDraft } from '@shared/domain/import/model-draft'
import { freshDraft, initialChannelParams } from './newGroupImportDraft'

interface RenderSyncOptions {
  allChannelsStable: ChannelDto[]
  shouldApplyDefaultChannel: boolean
  setShouldApplyDefaultChannel: Dispatch<SetStateAction<boolean>>
  draft: ImportDraft
  setDraft: Dispatch<SetStateAction<ImportDraft>>
  baselineJson: string
  setBaselineJson: (value: string) => void
  selectedChannel: ChannelDto | null
  payloadLocked: boolean
  applyConnectionMapping: () => void
  setConnectionParsedSuccess: Dispatch<SetStateAction<boolean>>
  autoFilledSkip: boolean
  setAutoFilledSkip: (value: boolean) => void
  setCredentialValidation: Dispatch<SetStateAction<CredentialValidationData | null>>
}

export function useNewGroupImportRenderSync({
  allChannelsStable,
  shouldApplyDefaultChannel,
  setShouldApplyDefaultChannel,
  draft,
  setDraft,
  baselineJson,
  setBaselineJson,
  selectedChannel,
  payloadLocked,
  applyConnectionMapping,
  setConnectionParsedSuccess,
  autoFilledSkip,
  setAutoFilledSkip,
  setCredentialValidation,
}: RenderSyncOptions): void {
  syncDefaultChannel({
    allChannelsStable,
    shouldApplyDefaultChannel,
    setShouldApplyDefaultChannel,
    draft,
    baselineJson,
    setDraft,
    setBaselineJson,
  })

  // Classic watch(selectedChannel, immediate): sync proxy, then run the
  // connection mapping (classic nextTick — here the batched adjustment
  // converges in the same re-render).
  const [lastSelectedChannel, setLastSelectedChannel] = useState<ChannelDto | null>(null)
  if (lastSelectedChannel !== selectedChannel) {
    setLastSelectedChannel(selectedChannel)
    if (selectedChannel && !payloadLocked) {
      if (!selectedChannel.capabilities.outbound_proxy && draft.proxy.mode !== 'inherit') {
        setDraft((current) => ({ ...current, proxy: { mode: 'inherit', url: '' } }))
      }
      applyConnectionMapping()
    }
  }

  function syncDefaultChannel({
    allChannelsStable,
    shouldApplyDefaultChannel,
    setShouldApplyDefaultChannel,
    draft,
    baselineJson,
    setDraft,
    setBaselineJson,
  }: Pick<
    RenderSyncOptions,
    | 'allChannelsStable'
    | 'shouldApplyDefaultChannel'
    | 'setShouldApplyDefaultChannel'
    | 'draft'
    | 'baselineJson'
    | 'setDraft'
    | 'setBaselineJson'
  >): void {
    // Only untouched fresh drafts adopt a default; older servers may not offer
    // the compatible channel, in which case retain the previous fallback.
    if (allChannelsStable.length === 0 || !shouldApplyDefaultChannel) return
    setShouldApplyDefaultChannel(false)
    if (JSON.stringify(draft) !== baselineJson) return
    const channel =
      allChannelsStable.find(({ channel_id }) => channel_id === 'openai_compatible') ??
      allChannelsStable[0]
    const params = initialChannelParams(channel)
    setDraft((current) => ({ ...current, channel_id: channel.channel_id, params }))
    setBaselineJson(JSON.stringify({ ...freshDraft(), channel_id: channel.channel_id, params }))
  }

  // Classic watch(channel_id): switching channels clears the autofill notice
  // and re-runs the connection mapping after channel state settles.
  const [lastDraftChannelId, setLastDraftChannelId] = useState(draft.channel_id)
  if (draft.channel_id !== lastDraftChannelId) {
    setLastDraftChannelId(draft.channel_id)
    setConnectionParsedSuccess(false)
  }

  // Classic watch(credentials, flush:'sync'): map a pasted connection JSON
  // before any draft-change watcher sees it. connectionAutoFilled skips the
  // adjustment for our own writes.
  const [lastCredentialsSeen, setLastCredentialsSeen] = useState(draft.credentials)
  if (draft.credentials !== lastCredentialsSeen) {
    setLastCredentialsSeen(draft.credentials)
    if (autoFilledSkip) {
      setAutoFilledSkip(false)
    } else {
      applyConnectionMapping()
    }
  }

  // Classic watch([channel_id, credentials, proxy]) → clear credentialValidation.
  const validationClearSignature = [
    draft.channel_id,
    draft.credentials,
    JSON.stringify(draft.proxy),
  ].join('')
  const [lastValidationSignature, setLastValidationSignature] = useState(validationClearSignature)
  if (validationClearSignature !== lastValidationSignature) {
    setLastValidationSignature(validationClearSignature)
    setCredentialValidation(null)
  }
}
