import * as stylex from '@stylexjs/stylex'
import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
import { Tooltip, Icon, Heading, Link, VStack, Text, Stack } from '@astryxdesign/core'
import { CircleArrowUp } from 'lucide-react'
import type { ReactNode } from 'react'
import { useIntl } from 'react-intl'

import type { ReleaseUpdateDto } from '@shared/control/resources/system-update'
import { formatLocalInstant } from '@shared/lib/format'

import { useT } from '../../app/i18n'

const styles = stylex.create({
  heading: {
    display: 'flex',
    flexDirection: 'row',
    minWidth: 0,
    minHeight: 26,
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
    flexWrap: 'wrap',
  },
  title: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'center',
    gap: 'var(--space-2-5)',
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
    letterSpacing: '-0.01em',
    lineHeight: 'var(--line-compact)',
  },
  dot: {
    flex: '0 0 auto',
    width: 6,
    height: 6,
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-action)',
  },
  actions: {
    display: 'flex',
    flex: '0 0 auto',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  updateLink: {
    display: 'inline-flex',
    width: 24,
    height: 24,
    flex: '0 0 auto',
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 'var(--radius-full)',
    color: {
      default: 'var(--color-warning)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-text)' },
    },
    transitionProperty: 'color, background-color',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
    backgroundColor: {
      default: null,
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-warning-bg)' },
    },
  },
})

// Section heading with the same "dot + bold" grammar as the monitor page's
// section titles (classic HomeSectionHeading).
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
    <VStack as="header" xstyle={styles.heading}>
      <Heading level={2} id={id} xstyle={styles.title}>
        <Stack as="span" xstyle={styles.dot} aria-hidden="true"  />
        {title}
      </Heading>
      {actions !== undefined && <Text as="div" type="inherit" display="block" xstyle={styles.actions}>{actions}</Text>}
    </VStack>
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
        xstyle={styles.updateLink}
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
