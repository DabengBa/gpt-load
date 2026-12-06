import * as stylex from '@stylexjs/stylex'

const NARROW = '@media (max-width: 560px)'

export const styles = stylex.create({
  page: {
    display: 'grid',
    minWidth: 0,
    width: '100%',
    marginInline: 'auto',
    paddingTop: 'var(--stage-padding-top)',
    paddingBottom: 'var(--stage-padding-bottom)',
    paddingInline: 'var(--stage-padding-inline)',
  },
  sheet: {
    display: 'grid',
    minWidth: 0,
    alignContent: 'start',
    gap: 'var(--space-3)',
  },

  title: {
    margin: 0,
    fontSize: 'var(--title-section)',
    fontWeight: 650,
  },
  summary: {
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    marginInlineEnd: 'auto',
    width: { default: 'auto', [NARROW]: '100%' },
  },
  skeleton: {
    display: 'grid',
    gap: 8,
  },
  state: {
    paddingBlock: 24,
  },
  // Classic AsyncRefreshIndicator — assertive only while active.
  refreshing: {
    position: 'absolute',
    width: 1,
    height: 1,
    overflow: 'hidden',
    clipPath: 'inset(50%)',
  },
  pagination: {
    display: 'flex',
    minHeight: 32,
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 10,
    paddingBlock: 4,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    justifyContent: { default: 'flex-end', [NARROW]: 'center' },
  },
  pageNumber: {
    minWidth: 24,
    textAlign: 'center',
    fontVariantNumeric: 'tabular-nums',
  },
  pageSize: {
    minWidth: 108,
  },
})
