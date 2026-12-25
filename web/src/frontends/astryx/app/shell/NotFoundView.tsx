import { Badge, Button, Card, Code, Divider, Heading, Stack, Text, Tooltip } from '@astryxdesign/core'
import { useLocation, useRouter } from '@tanstack/react-router'

import { decodedPathSegments } from '@shared/routing/safe-redirect'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../i18n'
import { RouteLink } from '../route-link'

export function NotFoundView() {
  const router = useRouter()
  const t = useT()
  const pathname = useLocation({ select: (location) => location.pathname })
  const decoded = decodedPathSegments(pathname).join('/')
  const displayPath = `/${decoded}`

  function goBack(): void {
    if (window.history.length > 1) {
      router.history.back()
      return
    }
    // Home is astryx-owned — stay in the SPA.
    void router.navigate({ to: pagePath('home') })
  }

  return (
    <Stack direction="vertical" align="center" padding={5}>
      <Card maxWidth={720} padding={5}>
        <Stack as="article" direction="vertical" gap={4}>
          <Stack direction="horizontal" align="center" justify="between" gap={3} wrap="wrap">
            <Stack direction="horizontal" align="center" gap={2}>
              <Badge variant="error" label="404" />
              <Text as="span" type="supporting" color="secondary">
                ROUTE_NOT_FOUND · MANAGEMENT_PLANE
              </Text>
            </Stack>
            <Text as="span" type="supporting" color="secondary">
              {t('common.appName')} · Console
            </Text>
          </Stack>

          <Divider />

          <Stack as="section" direction="vertical" gap={3} aria-labelledby="not-found-title">
            <Text as="p" type="supporting" color="secondary" display="block">
              {t('notFound.eyebrow')}
            </Text>
            <Heading level={1} id="not-found-title" tabIndex={-1}>
              {t('notFound.title')}
            </Heading>
            <Text as="p" type="body" color="secondary" display="block">
              {t('notFound.description')}
            </Text>

            <Card variant="muted" padding={3}>
              <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
                <Text as="span" type="supporting" color="secondary" textWrap="nowrap">
                  {t('notFound.requestedPath')}
                </Text>
                <Tooltip content={displayPath}>
                  <Code>{displayPath}</Code>
                </Tooltip>
              </Stack>
            </Card>

            <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
              <RouteLink to={pagePath('home')}>{t('notFound.backHome')}</RouteLink>
              <Button variant="secondary" label={t('notFound.backPrevious')} onClick={goBack} />
            </Stack>
          </Stack>
        </Stack>
      </Card>
    </Stack>
  )
}
