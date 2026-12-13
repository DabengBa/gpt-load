import * as stylex from '@stylexjs/stylex'
import { Banner, Button, EmptyState, Skeleton, TextInput, Popover } from '@astryxdesign/core'
import { ChevronDown, Search } from 'lucide-react'
import { type JSX, type KeyboardEvent, type RefObject } from 'react'
import type { ModelRouteScheduleIndexItemDto } from '@shared/control/resources/model-route-schedule'
import { pagePath } from '@shared/routing/page-routes'
import { useNavigate } from '@tanstack/react-router'
import { ModelOption } from './ModelOption'
import type { SchedulePanelLabels } from './SchedulePanel'

const styles = stylex.create({
  filters: {
    display: 'grid',
    minWidth: 0,
    alignContent: 'start',
    gridTemplateColumns: {
      default: 'minmax(0, 1fr)',
      '@media (max-width: 620px)': '1fr',
    },
    gap: 'var(--space-3)',
    width: '100%',
  },
  sidebarOnly: {
    display: { default: 'none', '@media (min-width: 1440px)': 'grid' },
  },
  searchControl: { minWidth: 0, width: '100%', boxSizing: 'border-box' },
})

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
  setSelectorOpen(open: boolean): void
  setSearch(value: string): void
  setModel(value: string): void
  refreshIndex(): void
  moveModelFocus(event: KeyboardEvent<HTMLElement>, index?: number): void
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
  const navigate = useNavigate()
  return (
    <div className="schedule-model-picker">
      <div className="schedule-model-search">
        <TextInput
          label={labels.model ?? ''}
          isLabelHidden
          width="100%"
          controlXstyle={styles.searchControl}
          size="sm"
          value={search}
          onChange={setSearch}
          onKeyDown={
            listID
              ? (event) => {
                  if (event.key === 'Enter' && filteredModels[0]) {
                    event.preventDefault()
                    setModel(filteredModels[0].external_model)
                  } else {
                    moveModelFocus(event)
                  }
                }
              : undefined
          }
          hasClear
          startIcon={<Search size={14} aria-hidden="true" />}
        />
      </div>
      <div
        id={listID}
        ref={listID ? modelOptionsRef : undefined}
        className="schedule-model-list"
        data-testid="schedule-model-list"
        role="group"
        aria-label={labels.selectModel ?? labels.model ?? ''}
      >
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
          <div className="schedule-model-empty" role="status">
            {indexItems.length === 0 ? (labels.noModels ?? '') : (labels.noMatchingModels ?? '')}
          </div>
        )}
        {indexItems.length === 0 && (
          <Button
            label={labels.importModels ?? ''}
            onClick={() => void navigate({ to: pagePath('import') })}
          />
        )}
      </div>
    </div>
  )
}

export function CompactModelSelector(props: SchedulePanelFilterBarProps) {
  const { labels, modelListID, selectorOpen, setSelectorOpen, setSearch, selectedModel } = props
  return (
    <div className="schedule-model-context">
      <div className="schedule-model-compact">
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
              <div className="schedule-model-popover">
                <ModelList {...props} compact />
              </div>
            ) : null
          }
        >
          {(triggerProps) => (
            <button
              {...triggerProps}
              type="button"
              className="schedule-model-selector"
              data-testid="schedule-model-selector"
              aria-label={labels.selectModel ?? labels.model ?? ''}
              aria-controls={modelListID}
            >
              <span className="schedule-model-name">{selectedModel || labels.selectModel}</span>
              <ChevronDown size={14} aria-hidden="true" />
            </button>
          )}
        </Popover>
      </div>
    </div>
  )
}
export function SchedulePanelFilterBar(props: SchedulePanelFilterBarProps) {
  const { labels, selectedIndexItem, indexPending, indexError, indexItems, refreshIndex } = props
  const navigate = useNavigate()
  return (
    <div
      {...stylex.props(
        styles.filters,
        selectedIndexItem && !indexPending && !indexError && styles.sidebarOnly,
      )}
      aria-label={labels.context ?? ''}
    >
      <div className="schedule-model-sidebar">
        <ModelList {...props} />
      </div>
      {!selectedIndexItem && <CompactModelSelector {...props} />}
      {!indexPending && !indexError && indexItems.length === 0 && (
        <div className="schedule-model-compact">
          <EmptyState title={labels.noModels ?? ''} />
          <Button
            label={labels.importModels ?? ''}
            onClick={() => void navigate({ to: pagePath('import') })}
          />
        </div>
      )}
      {indexPending ? (
        <div role="status" aria-label={labels.loadingOptions ?? ''}>
          <Skeleton height={44} radius={2} />
        </div>
      ) : indexError ? (
        <Banner
          status="error"
          title={indexError}
          endContent={
            <Button
              variant="secondary"
              size="sm"
              label={labels.retry ?? ''}
              onClick={() => void refreshIndex()}
            />
          }
        />
      ) : null}
    </div>
  )
}
