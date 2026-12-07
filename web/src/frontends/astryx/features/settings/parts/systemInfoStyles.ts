import * as stylex from '@stylexjs/stylex'

const narrow = '@media (max-width: 760px)'

const spin = stylex.keyframes({
  to: { transform: 'rotate(360deg)' },
})

export const styles = stylex.create({
  liveRegion: {
    position: 'absolute',
    width: 1,
    height: 1,
    overflow: 'hidden',
    clipPath: 'inset(50%)',
  },
  skeleton: { minHeight: 320 },
  panel: {
    minWidth: 0,
  },
  definition: {
    display: 'grid',
    margin: 0,
  },
  row: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'minmax(120px, 160px) minmax(0, 1fr)',
      [narrow]: '115px minmax(0, 1fr)',
    },
    columnGap: 'var(--space-4)',
  },
  term: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'center',
    borderBottomWidth: '1px',
    borderBottomStyle: 'dashed',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBlock: '10px',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
    fontWeight: 650,
  },
  termLast: {
    borderBottomWidth: 0,
  },
  detail: {
    display: 'flex',
    minWidth: 0,
    margin: 0,
    alignItems: 'center',
    borderBottomWidth: '1px',
    borderBottomStyle: 'dashed',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBlock: '10px',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
    overflowWrap: 'anywhere',
  },
  detailLast: {
    borderBottomWidth: 0,
  },
  inline: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  path: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) auto',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  pathText: {
    overflowWrap: 'anywhere',
  },
  mono: {
    fontFamily: 'var(--font-mono)',
  },
  version: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 'var(--space-3)',
  },
  updateControls: {
    display: 'flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  updateResult: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-1)',
    minWidth: 0,
  },
  updateInfo: { color: 'var(--color-action)' },
  updateSuccess: { color: 'var(--color-success)' },
  updateWarning: { color: 'var(--color-warning)' },
  updateDanger: { color: 'var(--color-danger)' },
  updateLink: {
    color: 'inherit',
    fontWeight: 650,
    textDecoration: 'underline',
    textUnderlineOffset: '2px',
  },
  refreshIcon: {
    animationName: {
      default: spin,
      '@media (prefers-reduced-motion: reduce)': 'none',
    },
    animationDuration: '900ms',
    animationTimingFunction: 'linear',
    animationIterationCount: 'infinite',
  },
  errorBox: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-danger)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-danger-bg)',
    color: 'var(--color-danger)',
    paddingBlock: 'var(--space-3)',
    paddingInline: 'var(--space-4)',
    fontSize: 'var(--text-sm)',
  },
  staleBanner: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    color: 'var(--color-warning)',
    fontSize: 'var(--text-sm)',
  },
  securityNote: {
    margin: 0,
    marginTop: 'var(--space-1)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
  },
})
