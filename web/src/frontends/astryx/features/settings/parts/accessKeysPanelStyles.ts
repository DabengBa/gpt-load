import * as stylex from '@stylexjs/stylex'

const narrow = '@media (max-width: 600px)'

export const styles = stylex.create({
  panel: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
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
  refreshing: {
    minHeight: 'var(--space-4)',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  loginNotice: {
    marginTop: 'var(--space-1)',
  },
  summaryStrip: {
    minWidth: 0,
    width: { default: 170, [narrow]: '100%' },
  },
  collectionToolbar: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'end',
    gap: 'var(--space-3)',
  },
  filterBar: {
    display: 'grid',
    flexGrow: 1,
    minWidth: 0,
    gridTemplateColumns: { default: 'minmax(0, 320px) minmax(0, 1fr)', [narrow]: 'minmax(0, 1fr)' },
    alignItems: 'end',
    gap: 'var(--space-3)',
  },
  filterField: {
    display: 'grid',
    gap: 'var(--space-1)',
    minWidth: 0,
  },
  filterResult: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: { default: 'flex-end', [narrow]: 'flex-start' },
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
  },
  skeletonGrid: {
    display: 'grid',
    gap: 'var(--space-2)',
  },
  srOnly: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    overflow: 'hidden',
    clip: 'rect(0 0 0 0)',
    whiteSpace: 'nowrap',
  },
})
