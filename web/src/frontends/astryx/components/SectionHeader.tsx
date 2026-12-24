import { Text } from '@astryxdesign/core'
import { VStack } from '@astryxdesign/core/VStack'
import { Heading } from '@astryxdesign/core/Heading'
import * as stylex from '@stylexjs/stylex'
import type { ReactNode } from 'react'

/**
 * Port of the classic ui/PanelHeader: bordered section heading with an
 * optional step chip and trailing actions slot.
 */
export function SectionHeader({
  headingId,
  title,
  description,
  step,
  actions,
}: {
  headingId: string
  title: ReactNode
  description?: ReactNode
  step?: number
  actions?: ReactNode
}) {
  return (
    <VStack as="header" xstyle={[styles.header, step !== undefined && styles.stepHeader]}>
      <Text as="div" type="inherit" display="block" xstyle={styles.copy}>
        <Heading level={2} id={headingId} xstyle={styles.heading}>
          {step !== undefined && (
            <Text as="span" type="inherit" xstyle={styles.step} aria-hidden="true">
              {step}
            </Text>
          )}
          <Text as="span" type="inherit" xstyle={styles.title}>{title}</Text>
        </Heading>
        {description !== undefined && (
          <Text as="p" display="block" xstyle={styles.description}>
            {description}
          </Text>
        )}
      </Text>
      {actions !== undefined && (
        <Text as="div" type="inherit" display="block" xstyle={[styles.actions, step !== undefined && styles.stepActions]}>
          {actions}
        </Text>
      )}
    </VStack>
  )
}

const styles = stylex.create({
  header: {
    display: 'flex',
    flexDirection: 'row',
    minHeight: 'var(--surface-header-min-height)',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-5)',
    marginBottom: 'var(--detail-panel-header-spacing)',
    borderBottomWidth: '1px',
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBottom: 'var(--space-4)',
  },
  copy: {
    minWidth: 0,
  },
  stepHeader: {
    alignItems: 'flex-start',
    flexWrap: 'wrap',
    gap: 'var(--space-2) var(--space-4)',
    minHeight: 0,
    marginBottom: 0,
    paddingBottom: 'var(--space-3)',
  },
  stepActions: {
    flexShrink: 1,
    minWidth: 0,
    maxWidth: '100%',
    paddingTop: '2px',
  },
  heading: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
    letterSpacing: 0,
  },
  title: {
    display: 'inline-flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 'var(--space-2)',
    minWidth: 0,
  },
  step: {
    display: 'grid',
    width: '20px',
    height: '20px',
    flexShrink: 0,
    placeItems: 'center',
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-action-soft)',
    color: 'var(--color-action)',
    fontSize: 'var(--text-meta)',
    fontWeight: 700,
    fontVariantNumeric: 'tabular-nums',
  },
  description: {
    maxWidth: '680px',
    marginTop: 'var(--space-1)',
    marginBottom: 0,
    marginLeft: 0,
    marginRight: 0,
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-meta)',
  },
  actions: {
    flexShrink: 0,
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
})
