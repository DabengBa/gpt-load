import * as stylex from '@stylexjs/stylex'
import {
  Button,
  CheckboxInput,
  SegmentedControl,
  SegmentedControlItem,
  Skeleton,
  TextInput,
  Tooltip,
  Icon,
  HStack,
  Stack,
  Text,
} from '@astryxdesign/core'
import { CircleDollarSign, Radar, RefreshCw, Search } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import type { ModelCandidate } from '@shared/control/resources/providers'
import type { ModelDiscoveryDrawerLabels } from '@shared/domain/models/model-draft'
import { useStableLoading } from '../../app/collection-loading'
import { DetailPanel } from '../../components/DetailPanel'
import { InlineNotice } from '../../components/InlineNotice'

export type DiscoveryFilter = 'unadded' | 'all'

/**
 * Classic features/models/ModelDiscoveryDrawer.vue — the candidate picker that
 * sits in a detail panel over the group models editor. Route-driven search and
 * filter stay internal drafts that publish outward on change.
 */
function useDiscoveryDraftState({
  open,
  candidates,
  currentIds,
  search,
  filter,
}: {
  open: boolean
  candidates: readonly ModelCandidate[]
  currentIds: readonly string[]
  search?: string
  filter?: DiscoveryFilter
}) {
  const [internalSearch, setInternalSearch] = useState(search ?? '')
  const [internalFilter, setInternalFilter] = useState<DiscoveryFilter>(filter ?? 'unadded')
  const [selectedIds, setSelectedIds] = useState<readonly string[]>([])

  // Classic watch(props.search/props.filter): external route values mirror
  // into the internal drafts (render adjustment — never paint stale values).
  const [lastSearch, setLastSearch] = useState(search)
  if (lastSearch !== search) {
    setLastSearch(search)
    setInternalSearch(search ?? '')
  }
  const [lastFilter, setLastFilter] = useState(filter)
  if (lastFilter !== filter) {
    setLastFilter(filter)
    setInternalFilter(filter ?? 'unadded')
  }

  // Classic watch(props.open): opening reseeds search/filter and drops the
  // previous selection.
  const [wasOpen, setWasOpen] = useState(open)
  if (wasOpen !== open) {
    setWasOpen(open)
    if (open) {
      setInternalSearch(search ?? '')
      setInternalFilter(filter ?? 'unadded')
      setSelectedIds([])
    }
  }

  const currentIdSet = new Set(currentIds.map((id) => id.trim()).filter(Boolean))
  // Classic watch(props.candidates/props.currentIds): prune selections that are
  // no longer pickable. Render-time adjustments against the previous prop
  // references — never paint stale selection state.
  const [lastCandidates, setLastCandidates] = useState(candidates)
  const [lastCurrentIds, setLastCurrentIds] = useState(currentIds)
  if (lastCandidates !== candidates || lastCurrentIds !== currentIds) {
    setLastCandidates(candidates)
    setLastCurrentIds(currentIds)
    const valid = new Set(candidates.map(({ id }) => id))
    setSelectedIds((current) => current.filter((id) => valid.has(id) && !currentIdSet.has(id)))
  }

  return {
    internalSearch,
    setInternalSearch,
    internalFilter,
    setInternalFilter,
    selectedIds,
    setSelectedIds,
    currentIdSet,
  }
}

function DiscoveryFilters({
  value,
  filter,
  disabled,
  labels,
  onSearchChange,
  onFilterChange,
}: {
  value: string
  filter: DiscoveryFilter
  disabled: boolean
  labels: ModelDiscoveryDrawerLabels
  onSearchChange: (value: string) => void
  onFilterChange: (filter: DiscoveryFilter) => void
}) {
  return (
    <HStack xstyle={styles.filters}>
      <TextInput
        controlXstyle={styles.search}
        label={labels.search}
        isLabelHidden
        placeholder={labels.search}
        startIcon={<Icon icon={Search} size="sm" />}
        value={value}
        hasClear
        size="sm"
        isDisabled={disabled}
        onChange={onSearchChange}
      />
      <SegmentedControl
        value={filter}
        label={labels.filterLabel}
        size="sm"
        isDisabled={disabled}
        onChange={(next) => {
          if (next === 'unadded' || next === 'all') onFilterChange(next)
        }}
      >
        <SegmentedControlItem value="all" label={labels.filterAll} />
        <SegmentedControlItem value="unadded" label={labels.filterUnadded} />
      </SegmentedControl>
    </HStack>
  )
}

function DiscoveryState({
  loading,
  loadingVisible,
  diagnostic,
  error,
  blocked,
  labels,
  onRetry,
}: {
  loading: boolean
  loadingVisible: boolean
  diagnostic?: ReactNode
  error: string
  blocked: boolean
  labels: ModelDiscoveryDrawerLabels
  onRetry: () => void
}) {
  if (loading || loadingVisible) {
    return (
      <Stack role="status" aria-label={labels.loading} xstyle={styles.skeleton}>
        <Skeleton height={58} radius={2} />
        <Skeleton height={58} radius={2} />
        <Skeleton height={58} radius={2} />
        <Skeleton height={58} radius={2} />
        <Skeleton height={58} radius={2} />
      </Stack>
    )
  }
  if (diagnostic) return <Stack xstyle={styles.state}>{diagnostic}</Stack>
  if (error) {
    return (
      <Stack xstyle={styles.state}>
        <InlineNotice
          tone="danger"
          action={
            <Button
              variant="ghost"
              size="sm"
              isDisabled={blocked}
              onClick={onRetry}
              icon={<Icon icon={RefreshCw} size="sm" />}
              label={labels.retry}
            />
          }
        >
          {error}
        </InlineNotice>
      </Stack>
    )
  }
  return null
}

function DiscoveryCandidateRow({
  candidate,
  added,
  selected,
  disabled,
  labels,
  onSelect,
}: {
  candidate: ModelCandidate
  added: boolean
  selected: boolean
  disabled: boolean
  labels: ModelDiscoveryDrawerLabels
  onSelect: (checked: boolean) => void
}) {
  return (
    <label {...stylex.props(styles.candidate, added && styles.candidateAdded)}>
      <CheckboxInput
        value={added || selected}
        isDisabled={disabled || added}
        label={added ? `${labels.alreadyAdded} · ${candidate.name}` : candidate.name}
        isLabelHidden
        disabledMessage={added ? labels.alreadyAdded : undefined}
        onChange={onSelect}
      />
      <Text as="span" type="inherit" xstyle={styles.identity}>
        <strong {...stylex.props(styles.identityName)} title={candidate.name}>
          {candidate.name}
        </strong>
        <code {...stylex.props(styles.identityId)} title={candidate.id}>
          {candidate.id}
        </code>
      </Text>
      <Text as="span" type="inherit" xstyle={styles.evidence}>
        {candidate.sources.includes('live') && (
          <Tooltip content={labels.sources.live}>
            <Text
              as="span"
              type="inherit"
              xstyle={[styles.statusIcon, styles.statusIconLive]}
              role="img"
              aria-label={labels.sources.live}
            >
              <Icon icon={Radar} size="md" />
            </Text>
          </Tooltip>
        )}
        {candidate.pricing_source && (
          <Tooltip content={labels.pricingDiscovered(candidate.pricing_source)}>
            <Text
              as="span"
              type="inherit"
              xstyle={[styles.statusIcon, styles.statusIconPricing]}
              role="img"
              aria-label={labels.pricingDiscovered(candidate.pricing_source)}
            >
              <Icon icon={CircleDollarSign} size="md" />
            </Text>
          </Tooltip>
        )}
      </Text>
    </label>
  )
}

function DiscoveryCandidateList({
  candidates,
  visibleCandidates,
  selected,
  currentIds,
  blocked,
  labels,
  onSelect,
}: {
  candidates: readonly ModelCandidate[]
  visibleCandidates: ModelCandidate[]
  selected: Set<string>
  currentIds: Set<string>
  blocked: boolean
  labels: ModelDiscoveryDrawerLabels
  onSelect: (candidate: ModelCandidate, checked: boolean) => void
}) {
  return (
    <fieldset {...stylex.props(styles.candidateList)}>
      <legend {...stylex.props(styles.srOnly)}>{labels.filterLabel}</legend>
      <HStack xstyle={styles.legend} role="group" aria-label={labels.legendLabel}>
        <Text as="span" type="inherit" xstyle={styles.legendItem}>
          <Text
            as="span"
            type="inherit"
            xstyle={[styles.statusIcon, styles.statusIconLive]}
            aria-hidden
          >
            <Icon icon={Radar} size="sm" />
          </Text>
          {labels.sources.live}
        </Text>
        <Text as="span" type="inherit" xstyle={styles.legendItem}>
          <Text
            as="span"
            type="inherit"
            xstyle={[styles.statusIcon, styles.statusIconPricing]}
            aria-hidden
          >
            <Icon icon={CircleDollarSign} size="sm" />
          </Text>
          {labels.pricingLegend}
        </Text>
      </HStack>
      {visibleCandidates.map((candidate) => (
        <DiscoveryCandidateRow
          key={candidate.id}
          candidate={candidate}
          added={currentIds.has(candidate.id)}
          selected={selected.has(candidate.id)}
          disabled={blocked}
          labels={labels}
          onSelect={(checked) => onSelect(candidate, checked)}
        />
      ))}
      {visibleCandidates.length === 0 && (
        <Text as="div" type="inherit" display="block" xstyle={styles.emptyFeedback}>
          <InlineNotice tone="warning">
            {candidates.length ? labels.noMatches : labels.empty}
          </InlineNotice>
        </Text>
      )}
    </fieldset>
  )
}

export function ModelDiscoveryDrawer({
  open,
  candidates,
  currentIds: currentIdList,
  loading,
  error,
  labels,
  dismissible = true,
  blocked = false,
  search,
  filter,
  diagnostic,
  footerActions,
  onOpenChange,
  onSearchChange,
  onFilterChange,
  onRetry,
  onConfirm,
}: {
  open: boolean
  candidates: readonly ModelCandidate[]
  currentIds: readonly string[]
  loading: boolean
  error: string
  labels: ModelDiscoveryDrawerLabels
  dismissible?: boolean
  blocked?: boolean
  search?: string
  filter?: DiscoveryFilter
  diagnostic?: ReactNode
  footerActions?: ReactNode
  onOpenChange: (open: boolean) => void
  onSearchChange: (search: string) => void
  onFilterChange: (filter: DiscoveryFilter) => void
  onRetry: () => void
  onConfirm: (candidates: ModelCandidate[]) => void
}) {
  const loadingVisible = useStableLoading(loading)
  const {
    internalSearch,
    setInternalSearch,
    internalFilter,
    setInternalFilter,
    selectedIds,
    setSelectedIds,
    currentIdSet: currentIds,
  } = useDiscoveryDraftState({ open, candidates, currentIds: currentIdList, search, filter })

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

  function setSearchValue(value: string): void {
    setInternalSearch(value)
    onSearchChange(value)
  }

  function setFilterValue(value: DiscoveryFilter): void {
    setInternalFilter(value)
    onFilterChange(value)
  }

  function setCandidate(candidate: ModelCandidate, checked: boolean): void {
    const next = new Set(selectedIds)
    if (checked) next.add(candidate.id)
    else next.delete(candidate.id)
    setSelectedIds([...next])
  }

  function toggleVisibleCandidates(): void {
    const next = new Set(selectedIds)
    if (allVisibleSelected) {
      for (const candidate of selectableVisible) next.delete(candidate.id)
    } else {
      for (const candidate of selectableVisible) next.add(candidate.id)
    }
    setSelectedIds([...next])
  }

  function confirm(): void {
    if (blocked || selectedIds.length === 0 || loading) return
    const picked = new Set(selectedIds)
    onConfirm(candidates.filter(({ id }) => picked.has(id)))
  }

  return (
    <DetailPanel
      isOpen={open}
      title={labels.title}
      subtitle={labels.description}
      dismissible={dismissible && !loading}
      onOpenChange={onOpenChange}
      footer={
        <HStack xstyle={styles.footer}>
          <HStack xstyle={styles.selection}>
            <Button
              variant="secondary"
              size="sm"
              isDisabled={blocked || loading || selectableVisible.length === 0}
              onClick={toggleVisibleCandidates}
              label={allVisibleSelected ? labels.deselectAll : labels.selectAll}
            />
            <Text as="span" type="inherit" aria-live="polite">
              {labels.selected(selectedIds.length)}
            </Text>
            <Text as="span" type="inherit" xstyle={styles.selectionDetail} aria-live="polite">
              {labels.selectedDetail(
                selectableVisible.filter(({ id }) => selected.has(id)).length,
                selectableVisible.length,
              )}
            </Text>
          </HStack>
          <HStack xstyle={styles.actions}>
            {footerActions}
            <Button
              variant="secondary"
              size="sm"
              isDisabled={blocked || loading}
              onClick={() => onOpenChange(false)}
              label={labels.cancel}
            />
            <Button
              size="sm"
              isDisabled={blocked || loading || selectedIds.length === 0}
              onClick={confirm}
              label={labels.confirm}
            />
          </HStack>
        </HStack>
      }
    >
      <DiscoveryFilters
        value={internalSearch}
        filter={internalFilter}
        disabled={blocked}
        labels={labels}
        onSearchChange={setSearchValue}
        onFilterChange={setFilterValue}
      />
      <Text as="div" type="inherit" display="block" aria-busy={loading || undefined}>
        <DiscoveryState
          loading={loading}
          loadingVisible={loadingVisible}
          diagnostic={diagnostic}
          error={error}
          blocked={blocked}
          labels={labels}
          onRetry={onRetry}
        />
        {!loading && !loadingVisible && !diagnostic && !error && (
          <DiscoveryCandidateList
            candidates={candidates}
            visibleCandidates={visibleCandidates}
            selected={selected}
            currentIds={currentIds}
            blocked={blocked}
            labels={labels}
            onSelect={setCandidate}
          />
        )}
      </Text>
    </DetailPanel>
  )
}

const styles = stylex.create({
  filters: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    marginBottom: 'var(--space-3)',
  },
  search: {
    flexGrow: 1,
    flexShrink: 1,
    flexBasis: '0%',
    minWidth: 0,
  },
  skeleton: {
    display: 'grid',
    gap: '2px',
    minHeight: '328px',
  },
  state: {
    display: 'grid',
    minHeight: '280px',
    alignItems: 'start',
    paddingTop: 'var(--space-3)',
  },
  candidateList: {
    display: 'grid',
    margin: 0,
    borderWidth: 0,
    padding: 0,
  },
  candidate: {
    display: 'grid',
    minHeight: 0,
    gridTemplateColumns: {
      default: 'auto minmax(0, 1fr) minmax(52px, auto)',
      '@media (max-width: 520px)': 'auto minmax(0, 1fr)',
    },
    alignItems: 'center',
    gap: '10px',
    borderBottomWidth: '1px',
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBlock: 'var(--space-3)',
    paddingInline: '1px',
    cursor: 'pointer',
  },
  candidateAdded: {
    color: 'var(--color-text-muted)',
    cursor: 'not-allowed',
  },
  identity: {
    display: 'grid',
    minWidth: 0,
    gap: '2px',
  },
  identityName: {
    minWidth: 0,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    fontSize: 'var(--text-sm)',
  },
  identityId: {
    minWidth: 0,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  evidence: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: { default: 'flex-end', '@media (max-width: 520px)': 'flex-start' },
    gridColumn: { default: null, '@media (max-width: 520px)': '2' },
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
  },
  statusIcon: {
    display: 'grid',
    width: '24px',
    height: '24px',
    placeItems: 'center',
    borderRadius: 'var(--radius-control)',
  },
  statusIconLive: {
    backgroundColor: 'var(--color-action-soft)',
    color: 'var(--color-action)',
  },
  statusIconPricing: {
    backgroundColor: 'var(--color-success-bg)',
    color: 'var(--color-success)',
  },
  emptyFeedback: {
    marginTop: 'var(--space-3)',
  },
  footer: {
    display: 'flex',
    width: '100%',
    alignItems: { default: 'center', '@media (max-width: 520px)': 'stretch' },
    flexDirection: { default: 'row', '@media (max-width: 520px)': 'column' },
    justifyContent: 'space-between',
    gap: 'var(--space-3)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  selection: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: { default: null, '@media (max-width: 520px)': 'space-between' },
    gap: 'var(--space-2)',
  },
  selectionDetail: {
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-label-xs)',
  },
  legend: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 'var(--space-2) var(--space-3)',
    borderBottomWidth: '1px',
    borderBottomStyle: 'solid',
    borderBottomColor: 'var(--color-border-subtle)',
    paddingBlockEnd: 'var(--space-2)',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-label-xs)',
  },
  legendItem: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 'var(--space-1)',
  },
  actions: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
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
