import { Text } from '@astryxdesign/core'
import { VStack } from '@astryxdesign/core/VStack'
import { Icon } from '@astryxdesign/core/Icon'
import * as stylex from '@stylexjs/stylex'
import { KeyRound, TriangleAlert } from 'lucide-react'

import type { AccessKeyReferenceDto } from '@shared/control/resources/groups'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../../app/i18n'
import { RouteLink } from '../../../app/route-link'

const styles = stylex.create({
  root: {
    display: 'grid',
    gridTemplateColumns: 'auto minmax(0, 1fr)',
    gap: 'var(--space-3)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'color-mix(in srgb, var(--color-warning) 38%, var(--color-border-subtle))',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-warning-bg)',
    color: 'var(--color-warning)',
    padding: 'var(--space-3)',
  },
  strong: { margin: 0 },
  paragraph: {
    margin: 0,
    marginTop: 'var(--space-1)',
  },
  list: {
    display: 'grid',
    gap: 'var(--space-2)',
    marginBlock: 'var(--space-3)',
    padding: 0,
    listStyle: 'none',
  },
  item: {
    display: 'flex',
    flexDirection: 'row',
    minHeight: '28px',
    alignItems: 'center',
    gap: 'var(--space-2)',
    color: 'var(--color-text)',
  },
  code: {
    color: 'var(--color-text-muted)',
    fontFamily: 'var(--font-mono)',
  },
  manageLink: {
    minHeight: '44px',
    display: 'inline-flex',
    alignItems: 'center',
  },
})

export function GroupInUseFeedback({ references }: { references: AccessKeyReferenceDto[] }) {
  const t = useT()
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.root} role="alert">
      <Icon icon={TriangleAlert} size="md" />
      <Text as="div" type="inherit" display="block">
        <strong {...stylex.props(styles.strong)}>{t('group.settings.delete.inUseTitle')}</strong>
        <Text as="p" display="block" xstyle={styles.paragraph}>
          {t('group.settings.delete.inUseDescription')}
        </Text>
        <VStack as="ul" xstyle={styles.list}>
          {references.map((reference) => (
            <VStack as="li" key={reference.id} xstyle={styles.item}>
              <Icon icon={KeyRound} size="sm" />
              <Text as="span" type="inherit">{reference.name}</Text>
              <code {...stylex.props(styles.code)}>#{reference.id}</code>
            </VStack>
          ))}
        </VStack>
        <RouteLink
          to={`${pagePath('settings')}?section=credentials`}
          {...stylex.props(styles.manageLink)}
        >
          {t('group.settings.delete.manageAccessKeys')}
        </RouteLink>
      </Text>
    </Text>
  )
}
