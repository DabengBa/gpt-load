import * as stylex from '@stylexjs/stylex'

const TABLET = '@media (max-width: 1080px)'
const CARD = '@media (max-width: 860px)'

// Keep domain-specific track widths with room for compact Table cell padding.
// CARD retains the existing 860px card layout and label/value subgrid.
const ADMIN_GRID =
  '96px 132px minmax(194px, 1fr) minmax(194px, 1.15fr) 120px minmax(100px, 0.42fr) minmax(128px, 0.6fr) 124px 58px'
const ADMIN_GRID_TABLET =
  '92px 132px minmax(184px, 1fr) minmax(174px, 1.1fr) 116px minmax(96px, 0.42fr) minmax(120px, 0.58fr) 120px 56px'
const SCOPED_GRID =
  '96px minmax(194px, 1.15fr) 120px minmax(100px, 0.42fr) minmax(128px, 0.6fr) 124px 58px'
const SCOPED_GRID_TABLET =
  '92px minmax(174px, 1.1fr) 116px minmax(96px, 0.42fr) minmax(120px, 0.58fr) 120px 56px'

export const styles = stylex.create({
  // LedgerRecordList port: the container is the grid.
  list: {
    display: 'grid',
    minWidth: 0,
    columnGap: { default: 0, [CARD]: 14 },
    rowGap: { [CARD]: 10 },
    overflowX: { default: 'auto', [CARD]: 'visible' },
    overflowY: { default: 'hidden', [CARD]: 'visible' },

    paddingTop: { [CARD]: 10 },
  },
  listAdmin: {
    gridTemplateColumns: {
      default: ADMIN_GRID,
      [TABLET]: ADMIN_GRID_TABLET,
      [CARD]: 'minmax(0, 1fr)',
    },
  },
  listScoped: {
    gridTemplateColumns: {
      default: SCOPED_GRID,
      [TABLET]: SCOPED_GRID_TABLET,
      [CARD]: 'minmax(0, 1fr)',
    },
  },
  rowGroup: { display: 'contents' },
  headRow: {
    display: { default: 'grid', [CARD]: 'none' },
    gridColumn: '1 / -1',
    gridTemplateColumns: 'subgrid',
    alignItems: 'stretch',
  },
  headCell: {
    fontWeight: 'inherit',
    display: 'grid',
    alignContent: 'center',
    justifySelf: 'stretch',
    textAlign: 'left',
    paddingBlock: 4,
    paddingInline: 8,
    borderBottomWidth: 1,
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border)',
  },
})
