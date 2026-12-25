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
export function ChannelIcon({ icon, mark, size = 16 }: { icon: string; mark: string; size?: number }) {
  const [instanceId] = useState(() => nextChannelIconInstanceId())
  const image = useMemo(() => {
    const markup = namespacedChannelIconMarkup(icon, instanceId)
    return markup === null ? null : channelIconImage(markup)
  }, [icon, instanceId])
  const rasterURL = channelIconRasterURL(icon)

  if (image !== null) {
    if (image.mode === 'mask') {
      return (
        <HStack
          as="span"
          align="center"
          justify="center"
          aria-hidden="true"
          data-channel-icon-mask=""
        >
          <img src={image.src} alt="" width={size} height={size} />
        </HStack>
      )
    }
    return (
      <HStack as="span" align="center" justify="center" aria-hidden="true">
        <img src={image.src} alt="" width={size} height={size} />
      </HStack>
    )
  }
  if (rasterURL !== null) {
    return (
      <HStack as="span" align="center" justify="center" aria-hidden="true">
        <img src={rasterURL} alt="" width={size} height={size} />
      </HStack>
    )
  }
  return <Badge variant="neutral" label={mark} aria-hidden="true" />
}
