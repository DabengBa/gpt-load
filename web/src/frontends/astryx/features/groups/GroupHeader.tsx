import { Badge, Divider, Heading, Icon, Stack, StackItem, Text } from '@astryxdesign/core'
import { ArrowLeft } from 'lucide-react'

import type { GroupSummaryDto } from '@shared/control/resources/groups'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'

function serviceBadgeVariant(
  status: GroupSummaryDto['service_status'],
): 'success' | 'error' | 'neutral' {
  if (status === 'available') return 'success'
  if (status === 'unavailable') return 'error'
  return 'neutral'
}

export function GroupHeader({ group }: { group: GroupSummaryDto }) {
  const t = useT()

  return (
    <Stack as="header" direction="vertical" gap={2}>
      <Stack direction="horizontal" align="center" justify="between" gap={3} wrap="wrap">
        <Stack direction="horizontal" align="center" gap={3} wrap="wrap">
          <RouteLink to={pagePath('groups')}>
            <Stack direction="horizontal" align="center" gap={1}>
              <Icon icon={ArrowLeft} size="sm" />
              <Text as="span" type="supporting">
                {t('group.backToGroups')}
              </Text>
            </Stack>
          </RouteLink>
          <StackItem size="static">
            <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
              <Heading level={1} id="group-detail-title">
                {group.name}
              </Heading>
              <Badge
                variant={serviceBadgeVariant(group.service_status)}
                icon={
                  group.service_status === 'available' ? (
                    <Icon icon="success" size="sm" aria-hidden="true" />
                  ) : undefined
                }
                label={t(`groups.collection.status.${group.service_status}`)}
              />
              {group.service_status === 'unavailable' && group.service_status_reason && (
                <Text as="span" type="supporting" color="secondary">
                  {t(`groups.collection.statusReason.${group.service_status_reason}`)}
                </Text>
              )}
            </Stack>
          </StackItem>
        </Stack>
        {/* Unified-mode portal target: GroupSettingsBaseForm teleports its
            enable switch here via createPortal. The id is contractual. */}
        <Stack id="group-header-actions" direction="horizontal" align="center" gap={2} wrap="wrap" />
      </Stack>
      <Divider />
    </Stack>
  )
}
