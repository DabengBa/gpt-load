import { Text } from '@astryxdesign/core'
import { VStack } from '@astryxdesign/core/VStack'
import { Heading } from '@astryxdesign/core/Heading'
import * as stylex from '@stylexjs/stylex'

const sectionStyles = stylex.create({
  section: {
    display: 'grid',
    gap: 'var(--space-4)',
    scrollMarginTop: '76px',
    minWidth: 0,
  },
  title: {
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
  },
  description: {
    margin: 0,
    marginTop: 'var(--space-1)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  rows: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    gap: 'var(--space-1)',
  },
})

/** Section chrome matching the classic `.settings-section` heading+rows shape. */
export function SettingsSectionFrame({
  id,
  title,
  description,
  children,
}: {
  id: string
  title: string
  description: string
  children: React.ReactNode
}) {
  return (
    <section id={id} tabIndex={-1} {...stylex.props(sectionStyles.section)}>
      <VStack as="header">
        <Heading level={2} xstyle={sectionStyles.title}>
          {title}
        </Heading>
        <Text as="p" display="block" xstyle={sectionStyles.description}>
          {description}
        </Text>
      </VStack>
      <Text as="div" type="inherit" display="block" xstyle={sectionStyles.rows}>{children}</Text>
    </section>
  )
}
