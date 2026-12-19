import * as stylex from '@stylexjs/stylex'

const NARROW = '@media (max-width: 480px)'
const TOUCH = '@media (max-width: 860px)'

const spin = stylex.keyframes({
  to: { transform: 'rotate(360deg)' },
})

export const styles = stylex.create({
  body: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
  conclusion: { display: 'grid', gap: 'var(--space-2)', overflowWrap: 'anywhere' },
  conclusionTitle: { margin: 0, fontSize: 'var(--text-md)', fontWeight: 600 },
  conclusionSuccess: { color: 'var(--color-success)' },
  conclusionDanger: { color: 'var(--color-danger)' },
  conclusionWarning: { color: 'var(--color-warning)' },
  conclusionText: { margin: 0, lineHeight: 'var(--line-normal)' },
  conclusionMeta: { margin: 0, color: 'var(--color-text-muted)', fontSize: 'var(--text-sm)' },
  technical: {
    borderTopWidth: 1,
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-subtle)',
    paddingTop: 'var(--space-3)',
  },
  technicalSummary: {
    color: 'var(--color-action)',
    cursor: 'pointer',
    marginBottom: 'var(--space-3)',
  },
  // Classic QueryFeedback state="loading": bordered sunken box + spinner,
  // role="status".
  loading: {
    display: 'flex',
    minHeight: 48,
    alignItems: 'center',
    gap: 'var(--space-2)',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-text-muted)',
    padding: 'var(--space-3)',
  },
  loadingSpin: {
    animationName: {
      default: spin,
      '@media (prefers-reduced-motion: reduce)': 'none',
    },
    animationDuration: '1s',
    animationTimingFunction: 'linear',
    animationIterationCount: 'infinite',
  },
  details: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'max-content minmax(0, 1fr)',
      [NARROW]: '1fr',
    },
    gap: { default: '8px var(--space-3)', [NARROW]: 'var(--space-1)' },
    margin: 0,
    fontSize: 'var(--text-sm)',
    lineHeight: 'var(--line-normal)',
  },
  detailsTerm: {
    color: 'var(--color-text-muted)',
  },
  // Classic `dd + dt { margin-top: var(--space-2) }` under 480px — StyleX
  // cannot express the sibling selector, so every dt after the first carries
  // the spacing explicitly.
  detailsTermSpaced: {
    marginTop: { default: 0, [NARROW]: 'var(--space-2)' },
  },
  detailsDesc: {
    display: 'flex',
    minWidth: 0,
    margin: 0,
    alignItems: 'center',
    gap: 'var(--space-2)',
    color: 'var(--color-text)',
    fontVariantNumeric: 'tabular-nums',
    overflowWrap: 'anywhere',
  },
  list: {
    display: 'grid',
    gap: 'var(--space-3)',
    margin: 0,
    padding: 0,
    listStyle: 'none',
  },
  row: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'baseline',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
  },
  identity: {
    minWidth: 0,
    color: 'var(--color-text)',
    fontWeight: 600,
    overflowWrap: 'anywhere',
  },
  outcome: {
    flex: 'none',
    fontSize: 'var(--text-sm)',
  },
  // --color-text-danger is not defined; use the app semantic danger token.
  outcomeSuccess: {
    color: 'var(--color-text-success, var(--color-text))',
  },
  outcomeDanger: {
    color: 'var(--color-danger)',
  },
  outcomeWarning: {
    color: 'var(--color-text-warning, var(--color-text))',
  },
  disabledBadge: {
    marginLeft: 'var(--space-2)',
  },
  meta: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 'var(--space-2)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  toggle: {
    display: 'grid',
    gap: 'var(--space-3)',
    borderTopWidth: 1,
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-subtle)',
    paddingTop: 'var(--space-3)',
  },
  toggleTitle: {
    margin: 0,
    color: 'var(--color-text)',
    // Classic declares var(--text-base), which is undefined — it resolves to
    // inherit, i.e. --text-body. Use the resolved value directly.
    fontSize: 'var(--text-body)',
    fontWeight: 600,
  },
  toggleHint: {
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
    lineHeight: 'var(--line-normal)',
  },
  toggleActions: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
  },
  toggleList: {
    display: 'grid',
    gap: 'var(--space-2)',
    margin: 0,
    padding: 0,
    listStyle: 'none',
  },
  toggleRow: {
    display: 'flex',
    alignItems: { default: 'center', [NARROW]: 'flex-start' },
    flexDirection: { default: 'row', [NARROW]: 'column' },
    justifyContent: 'space-between',
    gap: { default: 'var(--space-2)', [NARROW]: 'var(--space-1)' },
    minWidth: 0,
  },
  toggleIdentity: {
    minWidth: 0,
    color: 'var(--color-text)',
    fontWeight: 600,
    overflowWrap: 'anywhere',
  },
  toggleState: {
    flex: 'none',
    fontSize: 'var(--text-sm)',
  },
  toggleStateEnabled: {
    color: 'var(--color-text-success, var(--color-text))',
  },
  toggleStateDisabled: {
    color: 'var(--color-text-muted)',
  },
  toggleFooter: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  toggleNote: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  // Classic AppButton variant="link" size="inline" — baseline-aligned text
  // button that underlines on hover (same pattern as LogDetailDrawer).
  linkButton: {
    display: 'inline',
    minHeight: 0,
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: { default: 'var(--color-action)', '@media (hover: hover)': { default: null, ':hover': 'var(--color-action-hover)' } },
    padding: 0,
    verticalAlign: 'baseline',
    cursor: 'pointer',
    textDecorationLine: { default: 'none', '@media (hover: hover)': { default: null, ':hover': 'underline' } },
  },
  // Classic CopyChip — unbordered mono value+icon button with transient
  // feedback popover beneath it.
  copyChipWrap: {
    position: 'relative',
    display: 'inline-flex',
    width: 'auto',
    maxWidth: '100%',
    minWidth: 0,
  },
  copyChip: {
    display: 'inline-flex',
    width: 'auto',
    maxWidth: '100%',
    minWidth: 0,
    minHeight: { default: 'var(--control-compact)', [TOUCH]: 'var(--touch-target)' },
    alignItems: 'center',
    justifyContent: 'flex-start',
    gap: 7,
    borderWidth: 0,
    borderRadius: 'var(--radius-tag)',
    backgroundColor: { default: 'transparent', '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' } },
    color: { default: 'var(--color-text-faint)', '@media (hover: hover)': { default: null, ':hover': 'var(--color-action)' } },
    paddingBlock: 3,
    paddingInline: 0,
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
    cursor: 'pointer',
    transitionProperty: 'color, background-color',
    transitionDuration: 'var(--duration-fast)',
    transitionTimingFunction: 'var(--easing-standard)',
  },
  copyChipValue: {
    display: 'block',
    minWidth: 0,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  // [data-state] wins over :hover in the classic (equal specificity, later
  // rule) — so success/failure pin both slots.
  copyChipSuccess: {
    backgroundColor: {
      default: 'var(--color-surface-sunken)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
    color: { default: 'var(--color-success)', '@media (hover: hover)': { default: null, ':hover': 'var(--color-success)' } },
  },
  copyChipFailure: {
    backgroundColor: {
      default: 'var(--color-surface-sunken)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
    color: { default: 'var(--color-danger)', '@media (hover: hover)': { default: null, ':hover': 'var(--color-danger)' } },
  },
  copyChipFeedback: {
    position: 'absolute',
    zIndex: 80, // --z-popover (stylex requires a numeric literal)
    top: 'calc(100% + var(--space-1))',
    insetInlineStart: 0,
    width: 'max-content',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-feedback-success-border, var(--color-border-subtle))',
    borderRadius: 'var(--radius-tag)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-success)',
    paddingBlock: 5,
    paddingInline: 7,
    boxShadow: 'var(--shadow-card)',
    fontSize: 'var(--text-sm)',
    whiteSpace: 'nowrap',
    pointerEvents: 'none',
  },
  copyChipFeedbackFailure: {
    borderColor: 'var(--color-feedback-danger-border, var(--color-danger))',
    color: 'var(--color-danger)',
  },
})
