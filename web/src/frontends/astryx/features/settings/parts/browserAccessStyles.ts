import * as stylex from '@stylexjs/stylex'

const narrow = '@media (max-width: 800px)'

export const styles = stylex.create({
  blocks: {
    display: 'grid',
    gap: 'var(--space-5)',
  },
  corsForm: {
    display: 'grid',
    width: '100%',
    maxWidth: '960px',
    gridTemplateColumns: {
      default: 'repeat(2, minmax(0, 1fr))',
      [narrow]: '1fr',
    },
    gap: 'var(--space-3) var(--space-4)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingBlock: 'var(--space-3)',
    paddingInline: 'var(--space-4)',
  },
  field: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-1)',
  },
  fieldLabel: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
  },
  wide: {
    gridColumn: { default: '1 / -1', [narrow]: 'auto' },
  },
  switchField: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) auto',
    alignItems: 'center',
    gap: 'var(--space-3)',
  },
  switchText: {
    display: 'grid',
    gap: 'var(--space-1)',
  },
  switchTitle: {
    fontSize: 'var(--text-meta)',
    fontWeight: 600,
  },
  switchHint: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
  },
  notice: {
    margin: 0,
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'color-mix(in srgb, var(--color-warning) 34%, var(--color-border-subtle))',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-warning-bg)',
    color: 'var(--color-warning)',
    paddingBlock: '10px',
    paddingInline: '12px',
    fontSize: 'var(--text-sm)',
    lineHeight: 1.5,
    gridColumn: { default: '1 / -1', [narrow]: 'auto' },
  },
  summary: {
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
})
