import * as stylex from '@stylexjs/stylex'

export const styles = stylex.create({
  body: { display: 'grid', gap: 10 },
  result: {
    display: 'grid',
    gap: 10,
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: 'var(--color-border-subtle)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
    paddingBlock: 10,
    paddingInline: 12,
  },
  resultLabel: { fontSize: 'var(--text-sm)', fontWeight: 600 },
  resultHint: { color: 'var(--color-text-faint)', fontSize: 'var(--text-label-xs)' },
})
