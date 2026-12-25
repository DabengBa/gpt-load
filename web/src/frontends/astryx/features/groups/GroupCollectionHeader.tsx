import { Heading, Icon, IconButton, Stack, StackItem, Text, VisuallyHidden } from '@astryxdesign/core'
import { RefreshCw } from 'lucide-react'
import type { ReactNode } from 'react'

import { useMediaQuery } from '../../app/use-media-query'
import { useT } from '../../app/i18n'

/** Page heading and collection refresh action. */
export function GroupCollectionHeader({
  refreshing,
  refreshingLabel,
  onRefresh,
  children,
}: {
  refreshing: boolean
  refreshingLabel: string
  onRefresh: () => void
  children?: ReactNode
}) {
  const t = useT()
  const narrow = useMediaQuery('(max-width: 680px)')

  return (
    <>
      <Stack
        as="header"
        direction="horizontal"
        align="center"
        justify="between"
        gap={3}
        wrap="wrap"
      >
        <Heading level={1} id="groups-title">
          {t('groups.title')}
        </Heading>
        {!narrow && children && <StackItem size="fill">{children}</StackItem>}
        <IconButton
          variant="ghost"
          size="sm"
          label={t('groups.collection.retry')}
          icon={<Icon icon={RefreshCw} size="sm" />}
          isLoading={refreshing}
          onClick={onRefresh}
        />
      </Stack>
      {narrow && children}
      <VisuallyHidden>
        <Text as="span" type="inherit" aria-live="polite">
          {refreshingLabel}
        </Text>
      </VisuallyHidden>
    </>
  )
}
