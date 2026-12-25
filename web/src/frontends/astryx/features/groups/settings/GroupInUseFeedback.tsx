import { Banner, Code, Icon, Stack, Text } from '@astryxdesign/core'
import { KeyRound } from 'lucide-react'

import type { AccessKeyReferenceDto } from '@shared/control/resources/groups'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../../app/i18n'
import { RouteLink } from '../../../app/route-link'

export function GroupInUseFeedback({ references }: { references: AccessKeyReferenceDto[] }) {
  const t = useT()
  return (
    <Stack role="alert">
      <Banner
        status="warning"
        collapsible={false}
        title={t('group.settings.delete.inUseTitle')}
        description={t('group.settings.delete.inUseDescription')}
      >
        <Stack gap={3}>
          <Stack gap={2}>
            {references.map((reference) => (
              <Stack key={reference.id} direction="horizontal" align="center" gap={2}>
                <Icon icon={KeyRound} size="sm" />
                <Text as="span" type="body">
                  {reference.name}
                </Text>
                <Code color="secondary">#{reference.id}</Code>
              </Stack>
            ))}
          </Stack>
          <RouteLink to={`${pagePath('settings')}?section=credentials`}>
            {t('group.settings.delete.manageAccessKeys')}
          </RouteLink>
        </Stack>
      </Banner>
    </Stack>
  )
}
