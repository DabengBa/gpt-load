import * as stylex from '@stylexjs/stylex'

export const styles = stylex.create({
  root: {
    minWidth: 0,
  },
  notice: {
    marginTop: { default: 'var(--space-5)', ':empty': 0 },
  },
  steps: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-4)',
  },
  step: {
    minWidth: 0,
    paddingTop: 0,
    paddingBottom: 0,
  },
  stepHeader: {
    minWidth: 0,
  },
  stepBody: {
    minWidth: 0,
    marginTop: '8px',
    marginLeft: 0,
  },
  credentialsStep: {},
  modelsBody: {},
  requirement: {
    display: 'inline-flex',
    alignItems: 'center',
    borderRadius: 'var(--radius-tag)',
    paddingBlock: '2px',
    paddingInline: '8px',
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
    letterSpacing: 0,
  },
  requirementRequired: {
    backgroundColor: 'var(--color-action-soft)',
    color: 'var(--color-action)',
  },
  requirementOptional: {
    backgroundColor: 'var(--color-neutral-bg)',
    color: 'var(--color-text-faint)',
  },
  stepSummary: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '6px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  stepSummaryError: {
    color: 'var(--color-danger)',
  },
  modelsEmpty: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-2)',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    paddingBlock: 'var(--space-1)',
  },
  modelsActions: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
  },
  modelsToolbar: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    marginBottom: 'var(--space-3)',
  },
  modelEditor: {
    minWidth: 0,
  },
  saveBar: {
    marginTop: 'var(--space-4)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-raised)',
    backdropFilter: 'none',
    boxShadow: 'var(--shadow-overlay)',
  },
  createStatus: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'baseline',
    gap: 'var(--space-1) var(--space-2)',
    minWidth: 0,
    overflowWrap: 'anywhere',
  },
  error: {
    marginTop: 'var(--space-5)',
    outlineStyle: 'none',
  },
  linkButton: {
    display: 'inline',
    minHeight: 0,
    borderWidth: 0,
    backgroundColor: 'transparent',
    color: {
      default: 'var(--color-action)',
      '@media (hover: hover)': { default: null, ':hover': 'var(--color-action-hover)' },
    },
    padding: 0,
    verticalAlign: 'baseline',
    cursor: 'pointer',
    fontSize: 'inherit',
    textDecorationLine: {
      default: 'none',
      '@media (hover: hover)': { default: null, ':hover': 'underline' },
    },
  },
  errorContent: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-3)',
    flexWrap: 'wrap',
  },
  conflictGroups: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
  conflictGroup: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
  },
  conflictHelp: {
    display: 'block',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-sm)',
    marginTop: '2px',
  },
})
