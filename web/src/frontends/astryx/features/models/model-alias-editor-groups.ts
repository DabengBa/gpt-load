import {
  clientModel,
  type ModelDraftKey,
  type ModelDraftValue,
} from '@shared/domain/models/model-draft'

interface VisibleRow<T extends ModelDraftValue> {
  item: T
  index: number
}

interface VisibleGroup<T extends ModelDraftValue> {
  clientModel: string
  rows: VisibleRow<T>[]
}

type RenderItem<T extends ModelDraftValue> =
  | { kind: 'header'; key: string; group: VisibleGroup<T> }
  | { kind: 'row'; key: ModelDraftKey; item: T; index: number; nested: boolean }

export function groupVisibleRows<T extends ModelDraftValue>(
  value: T[],
  searchValue: string,
): VisibleGroup<T>[] {
  const query = searchValue.trim().toLocaleLowerCase()
  const rows = value.flatMap<VisibleRow<T>>((item, index) =>
    !query || `${item.id} ${item.name} ${item.alias}`.toLocaleLowerCase().includes(query)
      ? [{ item, index }]
      : [],
  )
  const visibleGroups: VisibleGroup<T>[] = []
  const byName = new Map<string, VisibleGroup<T>>()
  for (const row of rows) {
    const name = clientModel(row.item) || '\u0000'
    let group = byName.get(name)
    if (!group) {
      group = { clientModel: name, rows: [] }
      byName.set(name, group)
      visibleGroups.push(group)
    }
    group.rows.push(row)
  }
  return visibleGroups
}

export function buildRenderList<T extends ModelDraftValue>(
  visibleGroups: VisibleGroup<T>[],
  collapsedGroups: ReadonlySet<string>,
): RenderItem<T>[] {
  const renderList: RenderItem<T>[] = []
  for (const group of visibleGroups) {
    const collapsed = collapsedGroups.has(group.clientModel)
    if (group.rows.length > 1) {
      renderList.push({ kind: 'header', key: `group:${group.clientModel}`, group })
      if (collapsed) continue
    }
    const nested = group.rows.length > 1
    for (const row of group.rows) {
      renderList.push({ kind: 'row', key: row.item.key, item: row.item, index: row.index, nested })
    }
  }

  return renderList
}
