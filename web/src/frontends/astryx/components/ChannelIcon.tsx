import { HStack } from '@astryxdesign/core/HStack'
import { Text } from '@astryxdesign/core/Text'
import * as stylex from '@stylexjs/stylex'
import { useMemo, useState } from 'react'

import {
  channelIconRasterURL,
  namespacedChannelIconMarkup,
  nextChannelIconInstanceId,
} from '@shared/assets/channel-icons'

import { channelIconImage } from './channel-icon-image'

const styles = stylex.create({
  root: {
    display: 'inline-flex',
    flexShrink: 0,
    flexGrow: 0,
    alignItems: 'center',
    justifyContent: 'center',
    lineHeight: 1,
  },
  image: {
    display: 'block',
    width: '1em',
    height: '1em',
    objectFit: 'contain',
  },
  rasterImage: {
    borderRadius: '0.2em',
  },
  mask: (src: string) => ({
    width: '1em',
    height: '1em',
    backgroundColor: 'currentColor',
    maskImage: `url("${src}")`,
    maskPosition: 'center',
    maskRepeat: 'no-repeat',
    maskSize: 'contain',
  }),
  fallback: {
    display: 'inline-flex',
    flexShrink: 0,
    flexGrow: 0,
    alignItems: 'center',
    justifyContent: 'center',
    minWidth: '1.7em',
    height: '1.3em',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-tag)',
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-muted)',
    paddingInline: 3,
    paddingBlock: 0,
    fontFamily: 'var(--font-mono)',
    fontSize: '0.7em',
    fontWeight: 700,
    lineHeight: 1,
  },
})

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
        <HStack as="span" aria-hidden="true" xstyle={[styles.root, styles.mask(image.src)]} />
      )
    }
    return (
      <HStack as="span" aria-hidden="true" xstyle={styles.root}>
        <img src={image.src} alt="" {...stylex.props(styles.image)} />
      </HStack>
    )
  }
  if (rasterURL !== null) {
    return (
      <HStack as="span" aria-hidden="true" xstyle={styles.root}>
        <img src={rasterURL} alt="" {...stylex.props(styles.image, styles.rasterImage)} />
      </HStack>
    )
  }
  return (
    <Text display="inline" aria-hidden="true" xstyle={styles.fallback}>
      {mark}
    </Text>
  )
}
