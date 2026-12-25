import {
  Badge,
  Banner,
  Button,
  Card,
  Divider,
  Heading,
  Icon,
  Stack,
  StackItem,
  Text,
} from '@astryxdesign/core'
import { ArrowRight, KeyRound } from 'lucide-react'

import type { HomeBaseDto } from '@shared/control/resources/home'
import type { ReleaseUpdateDto } from '@shared/control/resources/system-update'
import type { MessageId } from '@shared/i18n/message-ids'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'
import { HomeReleaseUpdateLink } from './home-chrome'

const stepIds = [1, 2, 3] as const

export function HomeWelcome({
  base,
  update,
}: {
  base: HomeBaseDto
  update: ReleaseUpdateDto | null
}) {
  const t = useT()

  return (
    <Stack as="section" direction="vertical" gap={5} aria-labelledby="home-title">
      <Stack
        as="header"
        direction="horizontal"
        align="center"
        justify="between"
        gap={4}
        wrap="wrap"
      >
        <Stack direction="horizontal" align="center" gap={2}>
          <Heading level={1} id="home-title">
            {t('home.ledger.welcomeTitle')}
          </Heading>
          {update !== null && (
            <HomeReleaseUpdateLink currentVersion={base.version} update={update} />
          )}
        </Stack>
        <Button
          variant="primary"
          label={t('home.ledger.importCredentials')}
          icon={<Icon icon={KeyRound} size="sm" />}
          onClick={() =>
            // The import route is classic-owned: document navigation so the
            // server-side frontend selection runs.
            window.location.assign(`${pagePath('import')}?mode=new`)
          }
        />
      </Stack>

      <Divider />

      <Stack as="section" direction="vertical" gap={4} aria-labelledby="home-welcome-guide-title">
        <Text as="p" type="body" color="secondary" display="block">
          {t('home.ledger.welcomeDescription')}
        </Text>
        <Stack
          direction="horizontal"
          align="center"
          justify="between"
          gap={3}
          wrap="wrap"
        >
          <Heading level={2} id="home-welcome-guide-title">
            {t('home.ledger.welcomeGuideTitle')}
          </Heading>
          <Text as="span" type="supporting" color="secondary">
            {t('home.ledger.welcomeEstimatedTime')}
          </Text>
        </Stack>
        <Stack as="ol" direction="vertical" gap={2}>
          {stepIds.map((step) => (
            <Stack as="li" key={step} direction="vertical">
              <Card padding={3}>
                <Stack direction="horizontal" align="center" gap={3}>
                  <Badge variant="neutral" label={`0${step}`} />
                  <StackItem size="fill">
                    <Stack direction="vertical" gap={1}>
                      <Heading level={3}>
                        {t(`home.ledger.welcomeStep${step}Title` as MessageId)}
                      </Heading>
                      <Text as="p" type="supporting" color="secondary" display="block">
                        {t(`home.ledger.welcomeStep${step}Description` as MessageId)}
                      </Text>
                    </Stack>
                  </StackItem>
                  <Icon icon={ArrowRight} size="sm" />
                </Stack>
              </Card>
            </Stack>
          ))}
        </Stack>
        <Banner status="success" title={t('home.ledger.welcomeSecurityNote')} />
      </Stack>
    </Stack>
  )
}
