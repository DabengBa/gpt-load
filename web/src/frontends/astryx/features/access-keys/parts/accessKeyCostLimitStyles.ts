import * as stylex from '@stylexjs/stylex'

const COMPACT = '@media (max-width: 560px)'
const NARROW = '@media (max-width: 860px)'

export const styles = stylex.create({
  editor: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-4)',
  },
  section: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-3)',
  },
  // `.cost-limit-section + .cost-limit-section` — StyleX has no sibling
  // selectors, so the divider rides on the second section.
  sectionSibling: {
    borderTopWidth: 1,
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-subtle)',
    paddingTop: 'var(--space-4)',
  },
  sectionHeader: {
    display: 'flex',
    alignItems: { default: 'center', [COMPACT]: 'flex-start' },
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
  },
  sectionIntro: {
    minWidth: 0,
  },
  sectionTitle: {
    margin: 0,
    color: 'var(--color-text)',
    fontSize: 'var(--text-body)',
    fontWeight: 700,
  },
  sectionDescription: {
    margin: 0,
    marginTop: 'var(--space-1)',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    lineHeight: 1.45,
  },
  sectionToggle: {
    display: 'flex',
    alignItems: 'center',
    flex: '0 0 auto',
  },
  sectionContent: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-2)',
  },
  ruleList: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-2)',
  },
  rule: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-2)',
  },
  ruleRow: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) 56px',
    minWidth: 0,
    alignItems: 'center',
    gap: 'var(--space-2)',
  },
  ruleActions: {
    display: 'grid',
    width: '56px',
    gridAutoFlow: 'column',
    gridAutoColumns: '28px',
    alignItems: 'center',
  },
  // `.cost-limit-rule__remove/__add` — ghost icon tint. `xstyle` arrays reject
  // `false` entries, and StyleX pseudos can't express `:hover:not(:disabled)`,
  // so the enabled/disabled variants are two whole style objects.
  ruleActionTint: {
    color: 'var(--color-text-faint)',
  },
  ruleRemoveTint: {
    color: {
      default: 'var(--color-text-faint)',
      ':hover': 'var(--color-danger)',
    },
  },
  ruleAddTint: {
    color: {
      default: 'var(--color-text-faint)',
      ':hover': 'var(--color-action)',
    },
  },
  fieldsHeader: {
    display: 'grid',
    minWidth: 0,
    alignItems: 'end',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  fieldsHeaderTotal: {
    gridTemplateColumns: 'minmax(0, 1fr)',
  },
  fieldsHeaderPeriodic: {
    gridTemplateColumns: {
      default: 'minmax(0, 1fr) 76px 96px 64px',
      [COMPACT]: 'minmax(0, 1fr) 58px 76px 64px',
    },
  },
  inputGroup: {
    display: 'grid',
    width: '100%',
    minWidth: 0,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
  },
  inputGroupTotal: {
    gridTemplateColumns: 'minmax(0, 1fr)',
  },
  inputGroupPeriodic: {
    gridTemplateColumns: {
      default: 'minmax(0, 1fr) 76px 96px',
      [COMPACT]: 'minmax(0, 1fr) 58px 76px',
    },
  },
  // JS-driven `:focus-within` equivalent — the group frame owns the focus ring
  // while embedded controls stay borderless (same idiom as ModelPriceMatrix).
  inputGroupFocused: {
    borderColor: 'var(--color-focus)',
    boxShadow: 'var(--focus-ring)',
  },
  embeddedCell: {
    borderWidth: 0,
    borderRadius: 0,
    backgroundColor: 'transparent',
    height: { default: 'var(--control-xs)', [NARROW]: 'var(--touch-target)' },
  },
  // Classic: `:deep(.app-text-input) { padding-left: var(--space-2) }` — the
  // selector trigger keeps its own padding, so this rides on text inputs only.
  embeddedTextInput: {
    paddingInlineStart: 'var(--space-2)',
  },
  embeddedDivider: {
    borderInlineStartWidth: 1,
    borderInlineStartStyle: 'solid',
    borderInlineStartColor: 'var(--color-border-subtle)',
  },
  embeddedSelector: {
    alignSelf: 'stretch',
    minHeight: { default: 'var(--control-xs)', [NARROW]: 'var(--touch-target)' },
    fontSize: 'var(--text-meta)',
  },
  runtime: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) auto minmax(54px, auto)',
    minHeight: '18px',
    alignItems: 'center',
    gap: 'var(--space-2)',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  runtimeValue: {
    color: 'var(--color-text-muted)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-label-xs)',
    fontVariantNumeric: 'tabular-nums',
    fontWeight: 650,
    whiteSpace: 'nowrap',
  },
  // `.cost-limit-rule__runtime > :last-child` — applied to whichever element
  // closes the row (the runtime value when no tail cell renders).
  runtimeTail: {
    minWidth: 0,
    overflow: 'hidden',
    textAlign: 'right',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
})

export const quotaStyles = stylex.create({
  quota: {
    position: 'relative',
    display: 'block',
    width: '100%',
    minWidth: 0,
    height: '8px',
    overflow: 'hidden',
    borderRadius: '999px',
    backgroundColor: 'var(--color-surface-sunken)',
  },
  quotaCompact: {
    height: '6px',
  },
  quotaSuccess: {
    backgroundColor: 'var(--color-success-bg)',
  },
  quotaWarning: {
    backgroundColor: 'var(--color-warning-bg)',
  },
  quotaDanger: {
    backgroundColor: 'var(--color-danger-bg)',
  },
  quotaUnknown: {
    backgroundImage:
      'repeating-linear-gradient(135deg, var(--color-border-subtle), var(--color-border-subtle) 6px, var(--color-surface-sunken) 6px, var(--color-surface-sunken) 12px)',
  },
  quotaFill: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    left: 0,
    right: 'auto',
    borderRadius: 'inherit',
    backgroundColor: 'var(--color-success)',
  },
  quotaFillWarning: {
    backgroundColor: 'var(--color-warning)',
  },
  quotaFillDanger: {
    backgroundColor: 'var(--color-danger)',
  },
})
