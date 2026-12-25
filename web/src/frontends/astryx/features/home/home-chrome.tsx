import { Heading, Icon, Link, Stack, Tooltip } from '@astryxdesign/core'
import { CircleArrowUp } from 'lucide-react'
import type { ReactNode } from 'react'
import { useIntl } from 'react-intl'

import type { ReleaseUpdateDto } from '@shared/control/resources/system-update'
import { formatLocalInstant } from '@shared/lib/format'

import { useT } from '../../app/i18n'

export function HomeSectionHeading({
  id,
  title,
  actions,
}: {
  id?: string
  title: string
  actions?: ReactNode
}) {
  return (
    <Stack
      as="header"
      direction="horizontal"
      align="center"
      justify="between"
      gap={3}
      wrap="wrap"
    >
      <Heading level={2} id={id}>
        {title}
      </Heading>
      {actions !== undefined && (
        <Stack direction="horizontal" align="center" gap={2}>
          {actions}
        </Stack>
      )}
    </Stack>
  )
}

export function HomeReleaseUpdateLink({
  currentVersion,
  update,
}: {
  currentVersion: string
  update: ReleaseUpdateDto
}) {
  const intl = useIntl()
  const t = useT()
  const label = t('home.ledger.updateAvailableLabel', { version: update.version })
  const tooltip = t('home.ledger.updateAvailableTooltip', {
    current: currentVersion,
    latest: update.version,
    published: formatLocalInstant(update.published_at_ms, intl.locale),
  })
  return (
    <Tooltip content={tooltip}>
      <Link
        as="a"
        href={update.release_url}
        target="_blank"
        rel="noopener noreferrer"
        label={label}
      >
        <Icon icon={CircleArrowUp} size="sm" />
      </Link>
    </Tooltip>
  )
}
