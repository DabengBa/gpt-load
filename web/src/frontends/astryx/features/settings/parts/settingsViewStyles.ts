import * as stylex from '@stylexjs/stylex'

const singleColumn = '@media (max-width: 1199px)'
const narrow = '@media (max-width: 860px)'

export const styles = stylex.create({
  page: {
    width: '100%',
    paddingTop: '12px',
    paddingBottom: '12px',
    paddingInline: 'var(--stage-padding-inline)',
  },
  pageInner: {
    width: '100%',
    marginInline: 'auto',
  },
  sheet: {
    position: 'relative',
    display: 'grid',
    minWidth: 0,
    gap: '12px',
  },
  title: {
    margin: 0,
    fontSize: 'var(--text-heading-2-size, 20px)',
    fontWeight: 650,
  },
  refreshing: {
    position: 'absolute',
    width: '1px',
    height: '1px',
    overflow: 'hidden',
    clip: 'rect(0 0 0 0)',
    whiteSpace: 'nowrap',
  },
  layout: {
    display: 'grid',
    gridTemplateColumns: {
      default: '144px minmax(0, 1fr)',
      [narrow]: '1fr',
    },
    alignItems: 'start',
    gap: '16px',
  },
  content: {
    display: 'grid',
    minWidth: 0,
    gridTemplateColumns: {
      default: 'repeat(2, minmax(0, 1fr))',
      [singleColumn]: 'minmax(0, 1fr)',
    },
    alignItems: 'start',
    gap: '16px',
  },
  fullWidth: {
    gridColumn: '1 / -1',
  },
  contentSection: {
    minWidth: 0,
  },
  validation: {
    display: 'grid',
    gap: 'var(--space-2)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-danger)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-danger-bg)',
    paddingBlock: 'var(--space-3)',
    paddingInline: 'var(--space-4)',
    fontSize: 'var(--text-sm)',
  },
  validationTitle: {
    color: 'var(--color-danger)',
    fontWeight: 650,
  },
  validationList: {
    display: 'grid',
    gap: 'var(--space-1)',
    margin: 0,
    paddingInlineStart: 'var(--space-5)',
  },
  validationLink: {
    color: 'var(--color-danger)',
    backgroundColor: 'transparent',
    borderWidth: 0,
    borderStyle: 'none',
    padding: 0,
    textDecoration: 'underline',
    fontSize: 'inherit',
    fontFamily: 'inherit',
    cursor: 'pointer',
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
  skeleton: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
  saveBar: {
    marginInlineStart: { default: '160px', [narrow]: 0 },
    marginTop: 0,
    marginBottom: 0,
    minHeight: '44px',
    borderRadius: 0,
    boxShadow: 'none',
    paddingTop: '6px',
    paddingBottom: 'calc(6px + env(safe-area-inset-bottom))',
  },
  statusStack: {
    display: 'grid',
    gap: '2px',
  },
  statusStrong: {
    color: 'var(--color-text)',
    fontSize: 'var(--text-sm)',
    fontWeight: 650,
  },
  statusDetail: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
    overflowWrap: 'anywhere',
  },
  discardList: {
    display: 'grid',
    gap: 'var(--space-1)',
    margin: 0,
    paddingInlineStart: 'var(--space-5)',
  },
})
