import * as stylex from '@stylexjs/stylex'
import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
const narrow = '@media (max-width: 860px)'
const smallest = '@media (max-width: 560px)'

export const ledgerRecordStyles = stylex.create({
  record: {
    display: 'grid',
    gridColumn: { default: '1 / -1', [narrow]: '1' },
    gridTemplateColumns: {
      default: 'subgrid',
      [narrow]: 'var(--ledger-record-list-card-grid, minmax(0, 0.48fr) minmax(0, 1.52fr))',
    },
    alignItems: { default: 'center', [narrow]: 'start' },
    gap: { [narrow]: '14px 16px' },
    position: 'relative',
    minHeight: {
      default: 'var(--ledger-record-list-record-min-height, 96px)',
      [narrow]: '0',
    },
    borderTopWidth: '1px',
    borderTopStyle: 'solid',
    borderTopColor: {
      // Classic `.record:first-of-type` strengthens the top border — records
      // render as <tr> inside <tbody>, so first-of-type lands on the first
      // record regardless of row index.
      default: 'var(--color-border-subtle)',
      ':first-of-type': 'var(--color-border-control)',
      [narrow]: 'var(--color-border-subtle)',
    },
    borderWidth: { [narrow]: '1px' },
    borderStyle: { [narrow]: 'solid' },
    borderColor: { [narrow]: 'var(--color-border-subtle)' },
    borderRadius: { [narrow]: 'var(--radius-control)' },

    padding: {
      default: 'var(--ledger-record-list-record-padding, 14px 0)',
      [narrow]: '16px',
      [smallest]: '14px 13px',
    },
    transitionProperty: 'background-color',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
  },
  cell: {
    minWidth: 0,
    paddingInline: 0,
    justifySelf: 'stretch',
    textAlign: 'start',
  },
})
