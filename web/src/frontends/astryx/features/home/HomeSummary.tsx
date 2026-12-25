import { Heading, Stack, Text } from '@astryxdesign/core'
import { useIntl } from 'react-intl'

import type { HomeBaseDto } from '@shared/control/resources/home'
import type { ReleaseUpdateDto } from '@shared/control/resources/system-update'
import {
  formatDuration,
  formatInteger,
  formatLocalInstant,
  formatLocalTime,
} from '@shared/lib/format'

import { useT } from '../../app/i18n'
import { HomeReleaseUpdateLink } from './home-chrome'

export function HomeSummary({
  base,
  update,
  observedAtMs,
  uptimeNowMs,
}: {
  base: HomeBaseDto
  update: ReleaseUpdateDto | null
  observedAtMs: number | null
  uptimeNowMs: number
}) {
  const intl = useIntl()
  const t = useT()
  const updated = observedAtMs === null ? '—' : formatLocalTime(observedAtMs, intl.locale)
  const updatedTitle =
    observedAtMs === null ? undefined : formatLocalInstant(observedAtMs, intl.locale)

  return (
    <Stack
      as="header"
      direction="horizontal"
      align="center"
      justify="between"
      gap={5}
      wrap="wrap"
    >
      <Heading level={1} id="home-title">
        <Text as="span" type="inherit">
          <strong>{formatInteger(base.inventory.group_count, intl.locale)}</strong>{' '}
          <Text as="span" type="inherit" color="secondary">
            {t('home.ledger.factGroups')}
          </Text>
        </Text>
        <Text as="span" type="inherit" color="secondary" aria-hidden="true">
          {' '}
          ·{' '}
        </Text>
        <Text as="span" type="inherit">
          <strong>
            {formatInteger(base.inventory.available_credential_count, intl.locale)}/
            {formatInteger(base.inventory.credential_count, intl.locale)}
          </strong>{' '}
          <Text as="span" type="inherit" color="secondary">
            {t('home.ledger.factAvailableCredentials')}
          </Text>
        </Text>
        <Text as="span" type="inherit" color="secondary" aria-hidden="true">
          {' '}
          ·{' '}
        </Text>
        <Text as="span" type="inherit">
          <strong>{formatInteger(base.inventory.model_count, intl.locale)}</strong>{' '}
          <Text as="span" type="inherit" color="secondary">
            {t('home.ledger.factModels')}
          </Text>
        </Text>
      </Heading>
      <Stack direction="vertical" gap={1}>
        <Stack direction="horizontal" align="center" justify="between" gap={3}>
          <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
            {t('home.ledger.updated')}
          </Text>
          <Text as="span" type="supporting" textWrap="nowrap">
            <time title={updatedTitle}>{updated}</time>
          </Text>
        </Stack>
        <Stack direction="horizontal" align="center" justify="between" gap={3}>
          <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
            {t('home.ledger.version')}
          </Text>
          <Stack direction="horizontal" align="center" gap={1}>
            <Text as="span" type="supporting" textWrap="nowrap">
              {base.version}
            </Text>
            {update !== null && (
              <HomeReleaseUpdateLink currentVersion={base.version} update={update} />
            )}
          </Stack>
        </Stack>
        <Stack direction="horizontal" align="center" justify="between" gap={3}>
          <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
            {t('home.ledger.uptime')}
          </Text>
          <Text as="span" type="supporting" textWrap="nowrap">
            {formatDuration(base.started_at_ms, uptimeNowMs, intl.locale)}
          </Text>
        </Stack>
      </Stack>
    </Stack>
  )
}
