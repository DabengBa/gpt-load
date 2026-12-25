import {
  Banner,
  Button,
  EmptyState,
  Icon,
  Popover,
  ScrollableArea,
  Skeleton,
  Stack,
  Text,
  TextInput,
} from '@astryxdesign/core'
import { ChevronDown, Search } from 'lucide-react'
import { type JSX, type KeyboardEvent, type RefObject } from 'react'
import type { ModelRouteScheduleIndexItemDto } from '@shared/control/resources/model-route-schedule'
import { pagePath } from '@shared/routing/page-routes'
import { useNavigate } from '@tanstack/react-router'
import { useMediaQuery } from '../../app/use-media-query'
import { ModelOption } from './ModelOption'
import type { SchedulePanelLabels } from './SchedulePanel'

export interface SchedulePanelFilterBarProps {
  labels: Partial<SchedulePanelLabels>
  selectedModel: string
  selectedIndexItem: ModelRouteScheduleIndexItemDto | undefined
  indexItems: ModelRouteScheduleIndexItemDto[]
  filteredModels: ModelRouteScheduleIndexItemDto[]
  indexPending: boolean
  indexError: string
  modelListID: string
  modelOptionsRef: RefObject<HTMLDivElement | null>
  selectorOpen: boolean
  search: string
  setSelectorOpen: (open: boolean) => void
  setSearch: (value: string) => void
  setModel: (value: string) => void
  refreshIndex: () => void
  moveModelFocus: (event: KeyboardEvent<HTMLElement>, index?: number) => void
  compact?: boolean
}

function ModelList({
  labels,
  modelListID,
  search,
  setSearch,
  filteredModels,
  indexItems,
  selectedModel,
  modelOptionsRef,
  setModel,
  moveModelFocus,
  compact,
  indexError,
  indexPending,
}: SchedulePanelFilterBarProps): JSX.Element {
  const listID = compact ? modelListID : undefined
  const label = labels.selectModel ?? labels.model ?? ''
  const searchKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    if (event.key === 'Enter' && filteredModels[0]) {
      event.preventDefault()
      setModel(filteredModels[0].external_model)
    } else {
      moveModelFocus(event)
    }
  }
  return (
    <Stack direction="vertical" gap={2}>
      <TextInput
        label={label}
        isLabelHidden
        width="100%"
        size="sm"
        value={search}
        onChange={setSearch}
        onKeyDown={listID ? searchKeyDown : undefined}
        hasClear
        startIcon={<Icon icon={Search} size="sm" />}
      />
      <ScrollableArea
        height={compact ? 'min(320px, calc(100vh - 180px))' : 'min(520px, calc(100vh - 200px))'}
        label={label}
      >
        <Stack
          direction="vertical"
          gap={1}
          id={listID}
          ref={listID ? modelOptionsRef : undefined}
          data-testid="schedule-model-list"
          role="group"
          aria-label={label}
        >
          <ModelListItems
            listID={listID}
            filteredModels={filteredModels}
            selectedModel={selectedModel}
            setModel={setModel}
            moveModelFocus={moveModelFocus}
            indexPending={indexPending}
            indexError={indexError}
            indexItems={indexItems}
            labels={labels}
          />
        </Stack>
      </ScrollableArea>
    </Stack>
  )
}

type ModelListItemsProps = Pick<
  SchedulePanelFilterBarProps,
  | 'filteredModels'
  | 'selectedModel'
  | 'setModel'
  | 'moveModelFocus'
  | 'indexPending'
  | 'indexError'
  | 'indexItems'
  | 'labels'
> & { listID?: string }

function ModelListItems({
  listID,
  filteredModels,
  selectedModel,
  setModel,
  moveModelFocus,
  indexPending,
  indexError,
  indexItems,
  labels,
}: ModelListItemsProps): JSX.Element {
  const navigate = useNavigate()
  return (
    <>
      {filteredModels.map((item, index) => (
        <ModelOption
          key={item.external_model}
          item={item}
          selected={selectedModel === item.external_model}
          onSelect={() => setModel(item.external_model)}
          onKeyDown={listID ? (event) => moveModelFocus(event, index) : undefined}
        />
      ))}
      {!indexPending && !indexError && filteredModels.length === 0 && (
        <Stack padding={2} role="status">
          <Text as="span" type="supporting" color="secondary">
            {indexItems.length === 0 ? (labels.noModels ?? '') : (labels.noMatchingModels ?? '')}
          </Text>
        </Stack>
      )}
      {indexItems.length === 0 && (
        <Button
          label={labels.importModels ?? ''}
          onClick={() => void navigate({ to: pagePath('import') })}
        />
      )}
    </>
  )
}

export function CompactModelSelector(props: SchedulePanelFilterBarProps) {
  const { labels, selectorOpen, setSelectorOpen, setSearch, selectedModel } = props
  const wide = useMediaQuery('(min-width: 1440px)')
  if (wide) return null
  return (
    <Popover
      isOpen={selectorOpen}
      onOpenChange={(open) => {
        setSelectorOpen(open)
        if (!open) setSearch('')
      }}
      placement="below"
      alignment="start"
      width={300}
      hasAutoFocus
      label={labels.selectModel ?? labels.model ?? ''}
      content={
        selectorOpen ? (
          <Stack padding={2}>
            <ModelList {...props} compact />
          </Stack>
        ) : null
      }
    >
      {(triggerProps) => (
        <Button
          {...triggerProps}
          type="button"
          variant="secondary"
          size="sm"
          width="100%"
          label={labels.selectModel ?? labels.model ?? ''}
          endContent={<Icon icon={ChevronDown} size="sm" />}
          data-testid="schedule-model-selector"
        >
          <Text as="span" type="inherit" maxLines={1} data-testid="schedule-model-name">
            {selectedModel || labels.selectModel}
          </Text>
        </Button>
      )}
    </Popover>
  )
}

export function SchedulePanelFilterBar(props: SchedulePanelFilterBarProps) {
  const { labels, selectedIndexItem, indexPending, indexError, indexItems, refreshIndex } = props
  const wide = useMediaQuery('(min-width: 1440px)')
  if (!wide && selectedIndexItem && !indexPending && !indexError) return null

  return (
    <Stack
      direction="vertical"
      gap={3}
      width={wide ? 180 : '100%'}
      aria-label={labels.context ?? ''}
    >
      {wide && (
        <Stack direction="vertical" gap={2} data-testid="schedule-model-sidebar">
          <ModelList {...props} />
        </Stack>
      )}
      {!wide && !selectedIndexItem && <CompactModelSelector {...props} />}
      <FilterBarStatus
        wide={wide}
        indexPending={indexPending}
        indexError={indexError}
        indexItems={indexItems}
        labels={labels}
        refreshIndex={refreshIndex}
      />
    </Stack>
  )
}

function FilterBarStatus({
  wide,
  indexPending,
  indexError,
  indexItems,
  labels,
  refreshIndex,
}: Pick<
  SchedulePanelFilterBarProps,
  'indexPending' | 'indexError' | 'indexItems' | 'labels' | 'refreshIndex'
> & { wide: boolean }): JSX.Element | null {
  const navigate = useNavigate()
  if (!wide && !indexPending && !indexError && indexItems.length === 0) {
    return (
      <Stack direction="vertical" gap={2}>
        <EmptyState title={labels.noModels ?? ''} />
        <Button
          label={labels.importModels ?? ''}
          onClick={() => void navigate({ to: pagePath('import') })}
        />
      </Stack>
    )
  }
  if (indexPending) {
    return (
      <Stack role="status" aria-label={labels.loadingOptions ?? ''}>
        <Skeleton height={44} radius={2} />
      </Stack>
    )
  }
  if (indexError) {
    return (
      <Banner
        status="error"
        title={indexError}
        endContent={
          <Button
            variant="secondary"
            size="sm"
            label={labels.retry ?? ''}
            onClick={() => refreshIndex()}
          />
        }
      />
    )
  }
  return null
}
