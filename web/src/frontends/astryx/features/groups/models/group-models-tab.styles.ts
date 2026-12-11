import * as stylex from '@stylexjs/stylex'

export const styles = stylex.create({
  root: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    gap: 0,
    minWidth: 0,
    paddingTop: 0,
  },
  header: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
    marginBottom: 'var(--detail-panel-header-spacing)',
    borderBottomWidth: '1px',
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBottom: 'var(--space-4)',
  },
  heading: {
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
  },
  headerActions: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    minWidth: 0,
  },
  refreshing: {
    display: 'flex',
    justifyContent: 'flex-end',
    color: 'var(--color-text-faint)',
    paddingBottom: 'var(--space-2)',
  },
  skeleton: {
    display: 'grid',
    gap: '2px',
  },
  pricingCell: {
    display: 'flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: '4px 8px',
  },
  reasoningCell: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) auto',
    minWidth: 0,
    maxWidth: '180px',
    alignItems: 'center',
    gap: '8px',
  },
  scheduleControl: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '4px',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
  },

  testAlias: {
    display: 'inline-flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: '4px',
  },

  testAliasCode: {
    minWidth: 0,
    overflowWrap: 'anywhere',
    fontSize: 'var(--text-meta)',
  },
  pricingLink: {
    textDecoration: 'none',
    color: 'inherit',
  },
  scheduleLink: {
    color: 'var(--color-action)',
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
  },
  breakerSummary: {
    color: 'var(--color-text-muted)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-meta)',
    fontVariantNumeric: 'tabular-nums',
  },
})
