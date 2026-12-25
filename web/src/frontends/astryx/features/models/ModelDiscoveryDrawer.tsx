import {
  Badge,
  Button,
  Card,
  CheckboxInput,
  Code,
  Icon,
  SegmentedControl,
  SegmentedControlItem,
  Skeleton,
  Stack,
  StackItem,
  Text,
  TextInput,
  Tooltip,
  VisuallyHidden,
} from '@astryxdesign/core'
import { CircleDollarSign, Radar, RefreshCw, Search } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import type { ModelCandidate } from '@shared/control/resources/providers'
import type { ModelDiscoveryDrawerLabels } from '@shared/domain/models/model-draft'
import { useStableLoading } from '../../app/collection-loading'
import { useMediaQuery } from '../../app/use-media-query'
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
    <Stack direction="horizontal" align="center" gap={2} paddingBlockEnd={3}>
      <StackItem size="fill">
        <TextInput
          width="100%"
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
      </StackItem>
      <StackItem size="static">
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
      </StackItem>
    </Stack>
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
      <Stack direction="vertical" gap={1} minHeight={328} role="status" aria-label={labels.loading}>
        <Skeleton height={58} radius={2} />
        <Skeleton height={58} radius={2} />
        <Skeleton height={58} radius={2} />
        <Skeleton height={58} radius={2} />
        <Skeleton height={58} radius={2} />
      </Stack>
    )
  }
  if (diagnostic) {
    return (
      <Stack direction="vertical" minHeight={280} paddingBlockStart={3}>
        {diagnostic}
      </Stack>
    )
  }
  if (error) {
    return (
      <Stack direction="vertical" minHeight={280} paddingBlockStart={3}>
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
    <Card variant={added ? 'muted' : 'default'} padding={2}>
      <Stack as="label" direction="horizontal" align="center" gap={2}>
        <StackItem size="static">
          <CheckboxInput
            value={added || selected}
            isDisabled={disabled || added}
            label={added ? `${labels.alreadyAdded} · ${candidate.name}` : candidate.name}
            isLabelHidden
            disabledMessage={added ? labels.alreadyAdded : undefined}
            onChange={onSelect}
          />
        </StackItem>
        <StackItem size="fill">
          <Stack direction="vertical" gap={0}>
            <Tooltip content={candidate.name}>
              <Text
                as="span"
                type="body"
                weight="semibold"
                color={added ? 'secondary' : 'primary'}
                maxLines={1}
              >
                {candidate.name}
              </Text>
            </Tooltip>
            <Tooltip content={candidate.id}>
              <Code color="secondary">{candidate.id}</Code>
            </Tooltip>
          </Stack>
        </StackItem>
        <StackItem size="static">
          <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
            {candidate.sources.includes('live') && (
              <Tooltip content={labels.sources.live}>
                <Badge
                  variant="info"
                  icon={<Icon icon={Radar} size="sm" />}
                  label=""
                  role="img"
                  aria-label={labels.sources.live}
                />
              </Tooltip>
            )}
            {candidate.pricing_source && (
              <Tooltip content={labels.pricingDiscovered(candidate.pricing_source)}>
                <Badge
                  variant="success"
                  icon={<Icon icon={CircleDollarSign} size="sm" />}
                  label=""
                  role="img"
                  aria-label={labels.pricingDiscovered(candidate.pricing_source)}
                />
              </Tooltip>
            )}
          </Stack>
        </StackItem>
      </Stack>
    </Card>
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
    <Stack as="fieldset" direction="vertical" gap={2}>
      <VisuallyHidden>
        <legend>{labels.filterLabel}</legend>
      </VisuallyHidden>
      <Stack
        direction="horizontal"
        align="center"
        gap={3}
        wrap="wrap"
        paddingBlockEnd={2}
        role="group"
        aria-label={labels.legendLabel}
      >
        <Stack direction="horizontal" align="center" gap={1}>
          <Badge variant="info" icon={<Icon icon={Radar} size="sm" />} label="" aria-hidden />
          <Text as="span" type="supporting" color="secondary">
            {labels.sources.live}
          </Text>
        </Stack>
        <Stack direction="horizontal" align="center" gap={1}>
          <Badge
            variant="success"
            icon={<Icon icon={CircleDollarSign} size="sm" />}
            label=""
            aria-hidden
          />
          <Text as="span" type="supporting" color="secondary">
            {labels.pricingLegend}
          </Text>
        </Stack>
      </Stack>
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
        <Stack paddingBlockStart={3}>
          <InlineNotice tone="warning">
            {candidates.length ? labels.noMatches : labels.empty}
          </InlineNotice>
        </Stack>
      )}
    </Stack>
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

  const narrow = useMediaQuery('(max-width: 520px)')
  return (
    <DetailPanel
      isOpen={open}
      title={labels.title}
      subtitle={labels.description}
      dismissible={dismissible && !loading}
      onOpenChange={onOpenChange}
      footer={
        <Stack
          direction={narrow ? 'vertical' : 'horizontal'}
          align={narrow ? 'stretch' : 'center'}
          justify="between"
          gap={3}
          width="100%"
        >
          <Stack
            direction="horizontal"
            align="center"
            justify={narrow ? 'between' : 'start'}
            gap={2}
          >
            <Button
              variant="secondary"
              size="sm"
              isDisabled={blocked || loading || selectableVisible.length === 0}
              onClick={toggleVisibleCandidates}
              label={allVisibleSelected ? labels.deselectAll : labels.selectAll}
            />
            <Text as="span" type="supporting" color="secondary" aria-live="polite">
              {labels.selected(selectedIds.length)}
            </Text>
            <Text as="span" type="supporting" color="secondary" aria-live="polite">
              {labels.selectedDetail(
                selectableVisible.filter(({ id }) => selected.has(id)).length,
                selectableVisible.length,
              )}
            </Text>
          </Stack>
          <Stack direction="horizontal" align="center" gap={2}>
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
          </Stack>
        </Stack>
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
      <Stack direction="vertical" aria-busy={loading || undefined}>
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
      </Stack>
    </DetailPanel>
  )
}
