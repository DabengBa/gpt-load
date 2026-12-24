import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
import * as stylex from '@stylexjs/stylex'
import type { LucideIcon } from 'lucide-react'
import { CircleAlert, CircleCheck, CircleHelp, CircleOff } from 'lucide-react'

const NARROW = '@media (max-width: 520px)'
const TOUCH = '@media (max-width: 860px)'

export type StatusTone = 'neutral' | 'success' | 'warning' | 'danger'

export const badgeVariants = {
  neutral: 'neutral',
  success: 'success',
  warning: 'warning',
  danger: 'error',
} as const

// Classic StatusBadge always renders a tone icon (12px at compact size).
export const badgeIcons: Record<StatusTone, LucideIcon> = {
  neutral: CircleHelp,
  success: CircleCheck,
  warning: CircleAlert,
  danger: CircleOff,
}

export const styles = stylex.create({
  detail: {
    display: 'grid',
    minWidth: 0,
  },
  summary: {
    display: 'flex',
    flexDirection: 'row',
    alignItems: 'center',
    flexWrap: 'wrap',
    rowGap: 8,
    columnGap: 12,
    paddingBlock: 16,
    paddingInline: 0,
  },
  time: {
    marginLeft: 'auto',
    color: 'var(--color-text-faint)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-label-xs)',
  },
  requestId: {
    display: 'flex',
    width: '100%',
    minWidth: 0,
    alignItems: 'center',
    gap: 6,
  },
  requestIdCode: {
    minWidth: 0,
    overflow: 'hidden',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  requestIdCopy: {
    width: 28,
    height: 28,
    borderColor: 'transparent',
  },
  route: {
    display: 'flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 4,
  },
  routeCopyChip: {
    minHeight: 22,
    padding: 0,
  },
  section: {
    borderTopWidth: 1,
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-subtle)',
    paddingBlock: 16,
    paddingInline: 0,
  },
  attemptSection: {
    paddingBlock: 8,
  },
  sectionTitle: {
    marginTop: 0,
    marginBottom: 12,
    marginInline: 0,
    fontSize: 'var(--text-sm)',
    fontWeight: 650,
  },
  grid: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'repeat(2, minmax(0, 1fr))',
      [NARROW]: 'minmax(0, 1fr)',
    },
    rowGap: 12,
    columnGap: 18,
    margin: 0,
  },
  gridCell: {
    minWidth: 0,
  },
  term: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  description: {
    marginTop: 3,
    marginBottom: 0,
    marginInline: 0,
    color: 'var(--color-text)',
    fontSize: 'var(--text-sm)',
    overflowWrap: 'anywhere',
  },
  reasoning: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    fontWeight: 400,
  },
  wide: {
    gridColumn: {
      default: '1 / -1',
      [NARROW]: 'auto',
    },
  },
  errorMessage: {
    display: 'grid',
    gap: 4,
    marginTop: 16,
    borderLeftWidth: 2,
    borderLeftStyle: 'solid',
    borderLeftColor: 'var(--color-danger)',
    backgroundColor: 'var(--color-danger-bg)',
    paddingBlock: 10,
    paddingInline: 12,
  },
  errorMessageAttempt: {
    marginTop: 12,
    borderLeftColor: 'var(--color-border-control)',
    backgroundColor: 'transparent',
    paddingBottom: 0,
    paddingInlineEnd: 0,
  },
  errorMessageLabel: {
    margin: 0,
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  errorMessageCode: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'baseline',
    gap: 8,
    margin: 0,
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  errorMessageCodeValue: {
    color: 'var(--color-danger)',
    overflowWrap: 'anywhere',
  },
  errorMessageContent: {
    margin: 0,
    color: 'var(--color-text)',
    fontSize: 'var(--text-sm)',
    lineHeight: 1.6,
    overflowWrap: 'anywhere',
    whiteSpace: 'pre-wrap',
  },
  errorMessageCollapsed: {
    display: '-webkit-box',
    overflow: 'hidden',
    WebkitBoxOrient: 'vertical',
    WebkitLineClamp: 3,
  },
  // .log-attempt__reason .log-error-message__content--collapsed
  errorMessageCollapsedAttempt: {
    WebkitLineClamp: 2,
  },
  errorMessageToggle: {
    justifySelf: 'start',
    marginTop: 2,
  },
  formula: {
    display: 'grid',
    gap: 4,
    fontFamily: 'var(--font-mono)',
    lineHeight: 1.6,
  },
  cost: {
    display: 'flex',
    alignItems: 'center',
    gap: 6,
  },
  timingSlow: {
    color: 'var(--color-warning)',
  },
  timingFaulty: {
    color: 'var(--color-danger)',
  },
  modelObservation: {
    display: 'grid',
    gap: 10,
    marginTop: 12,
    borderLeftWidth: 2,
    borderLeftStyle: 'solid',
    borderLeftColor: 'var(--color-border-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingBlock: 10,
    paddingInline: 12,
  },
  modelObservationMismatch: {
    borderLeftColor: 'var(--color-warning)',
  },
  modelObservationHeading: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 10,
    fontSize: 'var(--text-label-xs)',
  },
  attemptChain: {
    margin: 0,
  },
  chainSummary: {
    display: 'flex',
    minHeight: 24,
    alignItems: 'center',
    gap: 6,
    color: 'var(--color-text)',
    cursor: 'pointer',
    fontSize: 'var(--text-sm)',
    fontWeight: 650,
    listStyleType: 'none',
  },
  chainCount: {
    color: 'var(--color-text-faint)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-label-xs)',
    fontWeight: 400,
  },
  attemptFirst: {
    marginTop: 4,
  },
  attemptBordered: {
    borderTopWidth: 1,
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-subtle)',
  },
  attempt: {
    paddingBlock: 8,
    paddingInline: 0,
  },
  attemptHeader: {
    display: 'flex',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 10,
    marginBottom: 8,
    color: 'var(--color-text)',
    fontSize: 'var(--text-sm)',
  },
  attemptPrimary: {
    display: 'grid',
    minWidth: 0,
    gap: 4,
  },
  attemptAction: {
    display: 'flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'baseline',
    gap: 6,
    color: 'var(--color-text)',
    fontSize: 'var(--text-label-xs)',
  },
  attemptActionLabel: {
    color: 'var(--color-text-faint)',
  },
  attemptReason: {
    marginTop: 8,
    borderLeftWidth: 2,
    borderLeftStyle: 'solid',
    borderLeftColor: 'var(--color-border-control)',
    paddingLeft: 12,
  },
  attemptDetails: {
    marginTop: 8,
  },
  attemptDetailsSummary: {
    display: 'flex',
    minHeight: 22,
    alignItems: 'center',
    gap: 6,
    color: 'var(--color-text-faint)',
    cursor: 'pointer',
    fontSize: 'var(--text-label-xs)',
    listStyleType: 'none',
  },
  usageChainGrid: {
    marginTop: 12,
  },
  attemptDetailsGrid: {
    marginTop: 10,
  },
  empty: {
    margin: 0,
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
  },
  badge: {
    fontWeight: 400,
  },
  skeletonSurface: {
    display: 'grid',
    minWidth: 0,
    alignContent: 'start',
    gap: 'var(--space-4)',
    minHeight: 660,
  },
  skeletonConcealed: {
    visibility: 'hidden',
  },
  srOnly: {
    position: 'absolute',
    width: 1,
    height: 1,
    margin: -1,
    padding: 0,
    overflow: 'hidden',
    clip: 'rect(0 0 0 0)',
    whiteSpace: 'nowrap',
    borderWidth: 0,
  },
  queryFeedback: {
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
  queryFeedbackError: {
    borderColor: 'var(--color-danger)',
    backgroundColor: 'var(--color-danger-bg)',
    color: 'var(--color-danger)',
  },
  queryFeedbackText: {
    minWidth: 0,
    flex: '1 1 auto',
  },
  queryFeedbackRetry: {
    display: 'inline-flex',
    flex: 'none',
    minHeight: 44,
    alignItems: 'center',
    gap: 'var(--space-1)',
    marginLeft: 'auto',
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: 'inherit',
    fontWeight: 650,
    whiteSpace: 'nowrap',
    cursor: 'pointer',
  },
  // Classic AppButton variant="link" size="inline" — a baseline-aligned text
  // button that underlines on hover.
  linkToggle: {
    display: 'inline',
    minHeight: 0,
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: {
      default: 'var(--color-action)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-action-hover)' },
    },
    padding: 0,
    // The astryx reset already applies `font: inherit` to buttons.
    verticalAlign: 'baseline',
    cursor: 'pointer',
    textDecorationLine: {
      default: 'none',
      '@media (hover: hover)': { default: null, ':hover': 'underline' },
    },
  },
  pricingModeIndicator: {
    display: 'inline-flex',
    width: 18,
    height: 18,
    flex: '0 0 18px',
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 0,
    borderRadius: 'var(--radius-tag)',
    backgroundColor: {
      default: 'transparent',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
    color: {
      default: 'var(--color-text-faint)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-text)' },
    },
    padding: 0,
    cursor: 'help',
    outlineWidth: { ':focus-visible': '2px' },
    outlineStyle: { ':focus-visible': 'solid' },
    outlineColor: { ':focus-visible': 'var(--color-focus)' },
    outlineOffset: { ':focus-visible': '2px' },
  },
  invalidInstant: {
    color: 'var(--color-danger)',
    overflowWrap: 'anywhere',
  },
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
    backgroundColor: {
      default: 'transparent',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-surface-sunken)' },
    },
    color: {
      default: 'var(--color-text-faint)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-action)' },
    },
    paddingBlock: 3,
    paddingInline: 0,
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-sm)',
    cursor: 'pointer',
    transitionProperty: 'color, background-color',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
  },
  // 图标模式没有文字撑开点击区，补足到与其他紧凑控件一致的尺寸。
  copyChipIcon: {
    width: 'var(--control-compact)',
    minWidth: 'var(--control-compact)',
    justifyContent: 'center',
    padding: 0,
  },
  copyChipSuccess: {
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-success)',
  },
  copyChipFailure: {
    backgroundColor: 'var(--color-surface-sunken)',
    color: 'var(--color-danger)',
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
  captureWarning: {
    color: 'var(--color-danger)',
    fontSize: 'var(--text-sm)',
  },
  dispatchBox: {
    display: 'grid',
    gap: 'var(--space-2)',
    marginTop: 'var(--space-2)',
    paddingTop: 'var(--space-2)',
    borderTopWidth: '1px',
    borderTopStyle: 'dashed',
    borderTopColor: 'var(--color-border-subtle)',
  },
  dispatchLink: {
    color: 'var(--color-action)',
    fontSize: 'var(--text-xs)',
    fontWeight: 600,
    textDecoration: 'underline',
    textUnderlineOffset: '2px',
    justifySelf: 'start',
  },
})

/** Classic AppDateTime with precision="second". */
