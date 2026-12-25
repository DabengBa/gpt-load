import { Card } from '@astryxdesign/core'
import type { ReactNode } from 'react'

import { useMediaQuery } from '../app/use-media-query'

export function ContentPanel({
  children,
  unframedCards = false,
  hidden = false,
}: {
  children: ReactNode
  unframedCards?: boolean
  hidden?: boolean
}) {
  const narrow = useMediaQuery('(max-width: 860px)')
  const unframed = unframedCards && narrow

  return (
    <Card
      variant={unframed ? 'transparent' : 'default'}
      padding={unframed ? 0 : 4}
      data-content-panel=""
      hidden={hidden}
    >
      {children}
    </Card>
  )
}
