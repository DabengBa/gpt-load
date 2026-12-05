import * as stylex from '@stylexjs/stylex'


export const styles = stylex.create({
  panel: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-3)',
  },
  headerRow: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'flex-start',
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
  },
  heading: {
    margin: 0,
    fontSize: 'var(--text-meta)',
    fontWeight: 650,
  },
  headingDescription: {
    margin: 0,
    marginTop: 'var(--space-1)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  nameCell: {
    minWidth: 0,
    color: 'var(--color-text)',
    fontWeight: 600,
    overflowWrap: 'anywhere',
  },
  scopeCell: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 5,
  },
  statusCell: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 5,
  },
  timeCell: {
    color: 'var(--color-text-muted)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
  },
  dialogBody: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
  scopeGroup: {
    display: 'grid',
    gap: 'var(--space-2)',
    borderWidth: 0,
    padding: 0,
    margin: 0,
  },
  scopeLegend: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    marginBottom: 'var(--space-1)',
  },
  scopeRow: {
    display: 'grid',
    gridTemplateColumns: 'auto minmax(0, 1fr)',
    alignItems: 'start',
    gap: 'var(--space-2)',
  },
  scopeText: {
    display: 'grid',
    gap: '2px',
  },
  scopeName: {
    fontSize: 'var(--text-sm)',
    fontWeight: 600,
  },
  scopeHint: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
  },
  secretValue: {
    display: 'block',
    maxWidth: '100%',
    paddingBlock: 'var(--space-2)',
    paddingInline: 'var(--space-3)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-code)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
    overflowWrap: 'anywhere',
    userSelect: 'all',
  },
  skeletonGrid: {
    display: 'grid',
    gap: 'var(--space-2)',
  },
})
