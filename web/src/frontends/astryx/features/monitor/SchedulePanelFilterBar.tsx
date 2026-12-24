import * as stylex from '@stylexjs/stylex'
import { Banner, Button, EmptyState, Skeleton, TextInput, Popover, Icon, Text } from '@astryxdesign/core'
import { ChevronDown, Search } from 'lucide-react'
import { type JSX, type KeyboardEvent, type RefObject } from 'react'
import type { ModelRouteScheduleIndexItemDto } from '@shared/control/resources/model-route-schedule'
import { pagePath } from '@shared/routing/page-routes'
import { useNavigate } from '@tanstack/react-router'
import { ModelOption } from './ModelOption'
import type { SchedulePanelLabels } from './SchedulePanel'

const WIDE = '@media (min-width: 1440px)'
const MOBILE = '@media (max-width: 767px)'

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
    display: { default: 'none', [WIDE]: 'grid' },
  },
  searchControl: { minWidth: 0, width: '100%', boxSizing: 'border-box' },
  sidebar: {
    display: { default: 'none', [WIDE]: 'grid' },
    alignContent: { default: null, [WIDE]: 'start' },
    gap: { default: null, [WIDE]: 'var(--space-2)' },
  },
  compact: {
    display: { default: null, [WIDE]: 'none' },
    minWidth: 0,
  },
  context: {
    minWidth: 0,
  },
  picker: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    gap: 'var(--space-2)',
    minWidth: 0,
  },
  popover: {
    padding: 'var(--space-2)',
    maxWidth: 'calc(100vw - 32px)',
  },
  list: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    minWidth: 0,
    alignContent: 'start',
    gap: '3px',
    maxHeight: 'max(8rem, calc(100dvh - 10rem))',
    overflowY: 'auto',
    overscrollBehavior: 'contain',
    scrollbarWidth: 'thin',
    scrollbarColor: 'var(--color-border-control) transparent',
  },
  listPopover: {
    maxHeight: '60dvh',
  },
  selector: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    minWidth: 0,
    width: '100%',
    boxSizing: 'border-box',
    minHeight: { default: 'var(--control-sm)', [MOBILE]: 'var(--touch-target)' },
    paddingBlock: '6px',
    paddingInline: '8px',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: {
      default: 'var(--color-surface)',
      '@media (hover: hover)': {
        default: null,
        ':hover': 'var(--color-interactive-hover)',
      },
    },
    color: 'var(--color-text)',
    font: 'inherit',
    fontSize: 'var(--text-meta)',
    textAlign: 'left',
    cursor: 'pointer',
    outline: { default: null, ':focus-visible': '2px solid var(--color-text)' },
    outlineOffset: { default: null, ':focus-visible': '2px' },
  },
  name: {
    flex: '1',
    minWidth: 0,
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  empty: {
    padding: '8px',
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-meta)',
  },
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
  const navigate = useNavigate()
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.picker}>
      <Text as="div" type="inherit" display="block">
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
          startIcon={<Icon icon={Search} size="sm" />}
        />
      </Text>
      <Text
        as="div"
        type="inherit"
        display="block"
        id={listID}
        ref={listID ? modelOptionsRef : undefined}
        xstyle={[styles.list, compact && styles.listPopover]}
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
          <Text as="div" type="inherit" display="block" xstyle={styles.empty} role="status">
            {indexItems.length === 0 ? (labels.noModels ?? '') : (labels.noMatchingModels ?? '')}
          </Text>
        )}
        {indexItems.length === 0 && (
          <Button
            label={labels.importModels ?? ''}
            onClick={() => void navigate({ to: pagePath('import') })}
          />
        )}
      </Text>
    </Text>
  )
}

export function CompactModelSelector(props: SchedulePanelFilterBarProps) {
  const { labels, selectorOpen, setSelectorOpen, setSearch, selectedModel } = props
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.context}>
      <Text as="div" type="inherit" display="block" xstyle={styles.compact}>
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
              <Text as="div" type="inherit" display="block" xstyle={styles.popover}>
                <ModelList {...props} compact />
              </Text>
            ) : null
          }
        >
          {(triggerProps) => (
            <Button
              {...triggerProps}
              type="button"
              variant="ghost"
              label={labels.selectModel ?? labels.model ?? ''}
              xstyle={styles.selector}
              data-testid="schedule-model-selector"
            >
              <Text as="span" type="inherit" xstyle={styles.name} data-testid="schedule-model-name">
                {selectedModel || labels.selectModel}
              </Text>
              <Icon icon={ChevronDown} size="sm" />
            </Button>
          )}
        </Popover>
      </Text>
    </Text>
  )
}
export function SchedulePanelFilterBar(props: SchedulePanelFilterBarProps) {
  const { labels, selectedIndexItem, indexPending, indexError, indexItems, refreshIndex } = props
  const navigate = useNavigate()
  return (
    <Text
      as="div"
      type="inherit"
      display="block"
      xstyle={[
        styles.filters,
        selectedIndexItem && !indexPending && !indexError && styles.sidebarOnly,
      ]}
      aria-label={labels.context ?? ''}
    >
      <Text as="div" type="inherit" display="block" xstyle={styles.sidebar} data-testid="schedule-model-sidebar">
        <ModelList {...props} />
      </Text>
      {!selectedIndexItem && <CompactModelSelector {...props} />}
      {!indexPending && !indexError && indexItems.length === 0 && (
        <Text as="div" type="inherit" display="block" xstyle={styles.compact}>
          <EmptyState title={labels.noModels ?? ''} />
          <Button
            label={labels.importModels ?? ''}
            onClick={() => void navigate({ to: pagePath('import') })}
          />
        </Text>
      )}
      {indexPending ? (
        <Text as="div" type="inherit" display="block" role="status" aria-label={labels.loadingOptions ?? ''}>
          <Skeleton height={44} radius={2} />
        </Text>
      ) : indexError ? (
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
      ) : null}
    </Text>
  )
}
