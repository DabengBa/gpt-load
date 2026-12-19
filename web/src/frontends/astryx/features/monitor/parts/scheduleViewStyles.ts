import * as stylex from '@stylexjs/stylex'

export const styles = stylex.create({
  page: {
    display: 'grid',
    minWidth: 0,
    padding: {
      default: '12px 16px 16px',
      '@media (max-width: 800px)': '12px',
    },
  },
  sheet: {
    display: 'grid',
    width: '100%',
    marginInline: 'auto',
    minWidth: 0,
    alignContent: 'start',
    gap: 0,
  },
  headerRow: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
    flexWrap: 'wrap',
  },
  title: {
    margin: 0,
    fontSize: 'var(--title-panel)',
    fontWeight: 650,
    lineHeight: '28px',
  },
  panel: {
    minWidth: 0,
    paddingTop: '8px',
  },
  switchFooter: { display: 'flex', flexWrap: 'wrap', justifyContent: 'flex-end', gap: 8 },
  switchError: { color: 'var(--color-danger)', fontSize: 'var(--text-sm)' },
})
