import type { ChannelDto } from '@shared/control/resources/channels'
import type { GroupOptionDto } from '@shared/control/types'
import { previewModelListRequestURL } from '@shared/lib/upstream-base-url'

export function groupModelListURL(selectedGroup: GroupOptionDto | null, selectedChannel: ChannelDto | null) {
  return selectedGroup && selectedChannel?.capabilities.model_discovery
      ? previewModelListRequestURL({
          channelId: selectedChannel.channel_id,
          baseURL: selectedGroup.params.base_url ?? '',
          defaultBaseURL: selectedChannel.default_base_url,
        })
      : null
}
