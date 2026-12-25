import type { ModelCandidate } from '@shared/control/resources/providers'

import type { DiscoveryFilter } from './ModelDiscoveryDrawer'

export interface DiscoverySelectionState {
  selectedIds: readonly string[]
  currentIds: Set<string>
  visibleCandidates: ModelCandidate[]
  selectableVisible: ModelCandidate[]
  allVisibleSelected: boolean
}

export interface DiscoverySelectionActions {
  setSearchValue: (value: string) => void
  setFilterValue: (value: DiscoveryFilter) => void
  setCandidate: (candidate: ModelCandidate, checked: boolean) => void
  toggleVisibleCandidates: () => void
  confirm: () => void
}

export function deriveDiscoverySelection({
  candidates,
  currentIds,
  selectedIds,
  internalSearch,
  internalFilter,
}: {
  candidates: readonly ModelCandidate[]
  currentIds: Set<string>
  selectedIds: readonly string[]
  internalSearch: string
  internalFilter: DiscoveryFilter
}): DiscoverySelectionState {
  const selected = new Set(selectedIds)
  const query = internalSearch.trim().toLocaleLowerCase()
  const visibleCandidates = candidates.filter(
    (candidate) =>
      (internalFilter === 'all' || !currentIds.has(candidate.id)) &&
      (!query ||
        `${candidate.name} ${candidate.id} ${candidate.sources.join(' ')}`
          .toLocaleLowerCase()
          .includes(query)),
  )
  const selectableVisible = visibleCandidates.filter((candidate) => !currentIds.has(candidate.id))
  const allVisibleSelected =
    selectableVisible.length > 0 &&
    selectableVisible.every((candidate) => selected.has(candidate.id))
  return { selectedIds, currentIds, visibleCandidates, selectableVisible, allVisibleSelected }
}

export function createDiscoverySelectionActions({
  selectedIds,
  selectableVisible,
  allVisibleSelected,
  blocked,
  loading,
  candidates,
  setInternalSearch,
  setInternalFilter,
  setSelectedIds,
  onSearchChange,
  onFilterChange,
  onConfirm,
}: {
  selectedIds: readonly string[]
  selectableVisible: ModelCandidate[]
  allVisibleSelected: boolean
  blocked: boolean
  loading: boolean
  candidates: readonly ModelCandidate[]
  setInternalSearch: (value: string) => void
  setInternalFilter: (value: DiscoveryFilter) => void
  setSelectedIds: (value: readonly string[]) => void
  onSearchChange: (value: string) => void
  onFilterChange: (value: DiscoveryFilter) => void
  onConfirm: (candidates: ModelCandidate[]) => void
}): DiscoverySelectionActions {
  return {
    setSearchValue(value: string) {
      setInternalSearch(value)
      onSearchChange(value)
    },
    setFilterValue(value: DiscoveryFilter) {
      setInternalFilter(value)
      onFilterChange(value)
    },
    setCandidate(candidate: ModelCandidate, checked: boolean) {
      const next = new Set(selectedIds)
      if (checked) next.add(candidate.id)
      else next.delete(candidate.id)
      setSelectedIds([...next])
    },
    toggleVisibleCandidates() {
      const next = new Set(selectedIds)
      if (allVisibleSelected) {
        for (const candidate of selectableVisible) next.delete(candidate.id)
      } else {
        for (const candidate of selectableVisible) next.add(candidate.id)
      }
      setSelectedIds([...next])
    },
    confirm() {
      if (blocked || selectedIds.length === 0 || loading) return
      const picked = new Set(selectedIds)
      onConfirm(candidates.filter(({ id }) => picked.has(id)))
    },
  }
}
