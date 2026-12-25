import { Badge, HStack } from '@astryxdesign/core'
import { useMemo, useState } from 'react'

import {
  channelIconRasterURL,
  namespacedChannelIconMarkup,
  nextChannelIconInstanceId,
} from '@shared/assets/channel-icons'

import { channelIconImage } from './channel-icon-image'

// Always pass channel-definition metadata. Mapping a ChannelID to an asset
// belongs to the channel definition/compiler, never to an individual view.
export function ChannelIcon({ icon, mark }: { icon: string; mark: string }) {
  const [instanceId] = useState(() => nextChannelIconInstanceId())
  const image = useMemo(() => {
    const markup = namespacedChannelIconMarkup(icon, instanceId)
    return markup === null ? null : channelIconImage(markup)
  }, [icon, instanceId])
  const rasterURL = channelIconRasterURL(icon)

  if (image !== null) {
    if (image.mode === 'mask') {
      return (
        <HStack as="span" align="center" justify="center" aria-hidden="true">
          <img src={image.src} alt="" width={16} height={16} />
        </HStack>
      )
    }
    return (
      <HStack as="span" align="center" justify="center" aria-hidden="true">
        <img src={image.src} alt="" width={16} height={16} />
      </HStack>
    )
  }
  if (rasterURL !== null) {
    return (
      <HStack as="span" align="center" justify="center" aria-hidden="true">
        <img src={rasterURL} alt="" width={16} height={16} />
      </HStack>
    )
  }
  return <Badge variant="neutral" label={mark} aria-hidden="true" />
}
