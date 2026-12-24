import * as stylex from '@stylexjs/stylex'
import { durationVars, easeVars } from '@astryxdesign/core/theme/tokens.stylex'
import { ledgerListVars } from './ledger-record.stylex'
const narrow = '@media (max-width: 860px)'
const smallest = '@media (max-width: 560px)'

export const ledgerRecordStyles = stylex.create({
  record: {
    display: 'grid',
    gridColumn: { default: '1 / -1', [narrow]: '1' },
    gridTemplateColumns: {
      default: 'subgrid',
      [narrow]: ledgerListVars.cardGrid,
    },
    alignItems: { default: 'center', [narrow]: 'start' },
    rowGap: { default: null, [narrow]: '14px' },
    columnGap: { default: null, [narrow]: '16px' },
    position: 'relative',
    minHeight: {
      default: ledgerListVars.recordMinHeight,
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
    borderWidth: { default: null, [narrow]: '1px' },
    borderStyle: { default: null, [narrow]: 'solid' },
    borderColor: { default: null, [narrow]: 'var(--color-border-subtle)' },
    borderRadius: { default: null, [narrow]: 'var(--radius-control)' },

    padding: {
      default: ledgerListVars.recordPadding,
      [narrow]: '16px',
      [smallest]: '14px 13px',
    },
    transitionProperty: 'background-color',
    transitionDuration: durationVars['--duration-fast'],
    transitionTimingFunction: easeVars['--ease-standard'],
  },
  cell: {
    minWidth: 0,
    paddingBlock: 0,
    paddingInline: 0,
    borderBottomWidth: 0,
    justifySelf: 'stretch',
    textAlign: 'start',
  },
})
