import * as stylex from '@stylexjs/stylex'

const wide = '@media (min-width: 861px)'
const narrow = '@media (max-width: 860px)'
const small = '@media (max-width: 640px)'

export const styles = stylex.create({
  root: {
    minWidth: 0,
  },
  toolbar: {
    display: 'flex',
    alignItems: { default: 'flex-end', [small]: 'stretch' },
    flexDirection: { default: 'row', [small]: 'column' },
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
    paddingBlock: '15px 13px',
  },
  search: {
    display: 'grid',
    width: { default: 'min(100%, 420px)', [small]: '100%' },
    minWidth: 0,
    gap: '5px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-meta)',
  },
  count: {
    flexShrink: 0,
    color: 'var(--color-text-faint)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-label-xs)',
  },
  groupCell: {
    gridColumn: '1 / -1',
    display: 'grid',
    gap: '6px',
  },
  groupToggle: {
    display: 'inline-flex',
    width: 'fit-content',
    alignItems: 'center',
    gap: '7px',
    paddingBlock: '2px',
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: 'var(--color-text)',
    cursor: { default: 'pointer', ':disabled': 'not-allowed' },
    opacity: { ':disabled': 0.7 },
    font: 'inherit',
    fontWeight: 600,
    padding: 0,
  },
  groupCount: {
    color: 'var(--color-text-faint)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'var(--text-meta)',
    fontWeight: 500,
  },
  recordInvalid: {
    backgroundColor: 'var(--color-danger-bg)',
  },
  recordNested: {
    borderLeftWidth: '2px',
    borderLeftStyle: 'solid',
    borderLeftColor: 'var(--color-border-subtle)',
    paddingLeft: '10px',
  },
  idCell: {
    display: 'grid',
    alignContent: 'center',
    gap: '5px',
    gridColumn: { [narrow]: '1 / -1' },
  },
  headerSplit: {
    borderBottomWidth: { default: '1px', [narrow]: 0 },
    borderBottomStyle: { default: 'solid', [narrow]: null },
    borderBottomColor: { default: 'var(--color-border-control)', [narrow]: null },
  },
  headerCellNowrap: {
    whiteSpace: { default: null, [wide]: 'nowrap' },
  },
  recordFirstSplit: {
    borderTopWidth: { default: null, [wide]: 0 },
  },
  idCode: {
    display: 'block',
    width: '100%',
    paddingInlineEnd: '38px',
    overflowWrap: 'anywhere',
    fontSize: 'var(--text-sm)',
  },
  idCodeSplit: {
    fontWeight: 650,
    color: 'var(--color-text)',
  },
  fieldWrap: {
    position: 'relative',
    display: 'flex',
    width: '100%',
    minHeight: { default: 'var(--control-sm)', [narrow]: 'var(--touch-target)' },
    maxWidth: { default: '300px', [narrow]: 'none' },
    alignItems: 'center',
  },
  input: {
    width: '100%',
    minHeight: 'var(--control-xs)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-text)',
    paddingBlock: '4px',
    paddingInline: '9px',
    paddingInlineEnd: '30px',
    fontFamily: 'var(--font-mono)',
    fontSize: { default: 'var(--text-meta)', [narrow]: '16px' },
  },
  inputInvalid: {
    borderColor: 'var(--color-danger)',
  },
  inputControl: {
    width: '100%',
    minHeight: 'var(--control-xs)',
    borderRadius: 'var(--radius-control)',
  },
  inputControlInline: {
    borderTopColor: {
      default: 'transparent',
      '@media (hover: hover)': {
        default: null,
        ':hover': 'var(--color-border-control)',
      },
      ':focus-within': 'var(--color-border-control)',
    },
    borderRightColor: {
      default: 'transparent',
      '@media (hover: hover)': {
        default: null,
        ':hover': 'var(--color-border-control)',
      },
      ':focus-within': 'var(--color-border-control)',
    },
    borderBottomColor: {
      default: 'transparent',
      '@media (hover: hover)': {
        default: null,
        ':hover': 'var(--color-border-control)',
      },
      ':focus-within': 'var(--color-border-control)',
    },
    borderLeftColor: {
      default: 'transparent',
      '@media (hover: hover)': {
        default: null,
        ':hover': 'var(--color-border-control)',
      },
      ':focus-within': 'var(--color-border-control)',
    },
    backgroundColor: {
      default: 'transparent',
      '@media (hover: hover)': {
        default: null,
        ':hover': 'var(--color-surface)',
      },
      ':focus-within': 'var(--color-surface)',
    },
  },
  inputControlNumeric: {
    fontVariantNumeric: 'tabular-nums',
  },
  inputControlInvalid: {
    borderColor: 'var(--color-danger)',
  },
  inputNative: {
    width: '100%',
    fontFamily: 'var(--font-mono)',
    fontSize: { default: 'var(--text-meta)', [narrow]: '16px' },
    paddingInline: '9px',
    paddingInlineEnd: '30px',
  },
  errorIndicator: {
    position: 'absolute',
    insetInlineEnd: '3px',
    display: 'grid',
    width: '28px',
    height: '28px',
    placeItems: 'center',
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: 'var(--color-danger)',
    cursor: 'help',
    padding: 0,
  },
  aliasCell: {
    display: 'grid',
    gap: 'var(--space-1)',
    gridColumn: { [narrow]: '1 / -1' },
    borderTopWidth: { [narrow]: '1px' },
    borderTopStyle: { [narrow]: 'solid' },
    borderTopColor: { [narrow]: 'var(--color-border-subtle)' },
    paddingTop: { [narrow]: '11px' },
  },
  aliasControl: {
    display: 'flex',
    minHeight: 'var(--control-sm)',
    alignItems: 'center',
    gap: '9px',
  },
  aliasField: {
    width: 'min(100%, 300px)',
    minWidth: 0,
    flexGrow: 1,
    maxWidth: { [narrow]: 'none' },
  },
  routeCell: {
    display: 'grid',
    minWidth: 0,
    alignContent: 'center',
    gap: '4px',
    gridColumn: { [narrow]: '1 / -1' },
  },
  routeInputs: {
    display: 'flex',
    alignItems: 'flex-start',
    gap: '8px',
  },
  splitRouteInput: {
    alignItems: 'center',
  },
  routeField: {
    width: 'min(96px, 100%)',
    position: 'relative',
  },
  routeFieldSplit: {
    width: '60px',
    minWidth: 0,
  },
  removeButtonSplit: {
    boxSizing: 'border-box',
    width: { default: '32px', [narrow]: 'var(--touch-target)' },
    height: { default: '32px', [narrow]: 'var(--touch-target)' },
    minHeight: { default: '32px', [narrow]: 'var(--touch-target)' },
    paddingBlock: 0,
    paddingInline: 0,
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: {
      default: 'var(--color-surface)',
      '@media (hover: hover)': {
        default: null,
        ':hover': 'var(--color-danger-bg)',
      },
    },
    color: 'var(--color-danger)',
  },
  thirdColumn: {
    minWidth: 0,
    gridColumn: { [narrow]: '1 / -1' },
  },
  extraColumn: {
    minWidth: 0,
    gridColumn: { [narrow]: '1 / -1' },
    display: 'grid',
    gap: 4,
    alignContent: 'center',
  },
  actions: {
    display: 'flex',
    justifyContent: 'flex-end',
    position: { [narrow]: 'absolute' },
    top: { [narrow]: '4px' },
    insetInlineEnd: { [narrow]: '4px' },
  },
  expandedActions: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '8px',
    gridColumn: { [narrow]: '1 / -1' },
  },
  mobileLabel: {
    display: { default: 'none', [narrow]: 'inline' },
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
    fontWeight: 560,
  },
  disabledCell: {
    opacity: 0.55,
  },
  empty: {
    gridTemplateColumns: 'minmax(0, 1fr)',
    minHeight: '58px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    textAlign: 'center',
  },
  emptyCell: {
    gridColumn: '1 / -1',
  },
  add: {
    marginTop: '10px',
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
