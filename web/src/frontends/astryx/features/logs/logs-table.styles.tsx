import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
import * as stylex from '@stylexjs/stylex'

const CARD = '@media (max-width: 860px)'

export const styles = stylex.create({
  scrollWrapper: {
    minWidth: 0,
    maxWidth: '100%',
    overflowX: { default: 'auto', [CARD]: 'clip' },
    overflowY: { default: 'hidden', [CARD]: 'visible' },
  },
  tableSurface: {
    backgroundColor: { default: 'var(--color-surface)', [CARD]: 'transparent' },
    width: '100%',
    maxWidth: { [CARD]: '100%' },
    display: { [CARD]: 'block' },
  },
  tableSurfaceAdmin: {
    minWidth: { default: 1180, [CARD]: 0 },
  },
  tableSurfaceScoped: {
    minWidth: { default: 820, [CARD]: 0 },
  },
  headerRow: {
    backgroundColor: 'var(--color-surface-sunken)',
    display: { [CARD]: 'none' },
  },
  headerCell: {
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-secondary)',
    fontFamily: 'var(--font-family-body)',
    fontSize: 'var(--text-label-size)',
    fontWeight: 'var(--font-weight-semibold)',
    letterSpacing: 'normal',
    textTransform: 'none',
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border)',
    paddingBlock: 4,
    paddingInline: 8,
    textAlign: 'left',
    whiteSpace: 'nowrap',
  },
  bodyRow: {
    position: { [CARD]: 'relative' },
    display: { [CARD]: 'grid' },
    gridTemplateColumns: { [CARD]: 'minmax(0, 1fr)' },
    maxWidth: { [CARD]: '100%' },
    boxSizing: 'border-box',
    rowGap: { [CARD]: 10 },
    marginBottom: { [CARD]: 10 },
    paddingBlock: { [CARD]: 14 },
    paddingInline: { [CARD]: 14 },
    borderStyle: { [CARD]: 'solid' },
    borderWidth: { [CARD]: 1 },
    borderColor: { [CARD]: 'var(--color-border-subtle)' },
    borderRadius: { [CARD]: 'var(--radius-control)' },
    backgroundColor: {
      default: 'var(--color-surface)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
    transitionProperty: 'background-color',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
  },
  bodyCell: {
    display: { [CARD]: 'block' },
    backgroundColor: 'inherit',
    color: 'var(--color-text-primary)',
    fontSize: { default: 'var(--text-body)', [CARD]: 'var(--text-sm)' },
    fontWeight: 400,
    paddingBlock: { default: 4, [CARD]: 0 },
    paddingInline: { default: 8, [CARD]: 0 },
    borderBottomWidth: { [CARD]: 0 },
    verticalAlign: 'middle',
    minWidth: 0,
  },
  bodyCellCardAction: {
    position: { [CARD]: 'static' },
    padding: { [CARD]: 0 },
  },
  cellInner: {
    display: { [CARD]: 'grid' },
    gridTemplateColumns: { [CARD]: 'minmax(104px, 0.42fr) minmax(0, 1.58fr)' },
    columnGap: { [CARD]: 14 },
    alignItems: { [CARD]: 'start' },
    minWidth: 0,
  },
  cellInnerTime: {
    display: { [CARD]: 'block' },
    paddingRight: { [CARD]: 48 },
  },
})
