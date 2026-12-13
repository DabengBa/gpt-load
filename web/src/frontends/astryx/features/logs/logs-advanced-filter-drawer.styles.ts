import * as stylex from '@stylexjs/stylex'

// Classic breakpoints: the two-column field grid collapses to one column at
// <=520px, and the footer action pair switches to a 2-up grid there.
const NARROW = '@media (max-width: 520px)'

export const styles = stylex.create({
  form: {
    display: 'grid',
    minWidth: 0,
    gap: 0,
  },
  section: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-3)',
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBlock: 'var(--space-4)',
  },
  // Classic .logs-advanced__section:last-child — the trailing section drops
  // its divider.
  sectionFlush: {
    borderBottomWidth: 0,
  },
  sectionTitle: {
    margin: 0,
    color: 'var(--color-text)',
    fontSize: 'var(--text-sm)',
    fontWeight: 650,
  },
  grid: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'repeat(2, minmax(0, 1fr))',
      [NARROW]: 'minmax(0, 1fr)',
    },
    columnGap: 10,
    rowGap: 12,
  },
  // Classic ledger drawer footer: space-between row that stacks at <=520px.
  footer: {
    display: 'flex',
    width: '100%',
    alignItems: {
      default: 'center',
      [NARROW]: 'stretch',
    },
    flexDirection: {
      default: 'row',
      [NARROW]: 'column',
    },
    justifyContent: 'space-between',
    gap: 14,
  },
  footerActions: {
    display: {
      default: 'inline-flex',
      [NARROW]: 'grid',
    },
    gridTemplateColumns: {
      default: 'none',
      [NARROW]: 'repeat(2, minmax(0, 1fr))',
    },
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
})
