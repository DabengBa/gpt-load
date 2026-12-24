import { useQuery } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'

import type { ModelProbeTargetDto } from '@shared/control/resources/model-probe'
import {
  modelRouteScheduleDetailQueryOptions,
  modelRouteScheduleIndexQueryOptions,
  type ModelRouteScheduleDetailDto,
} from '@shared/control/resources/model-route-schedule'
import { resolveSchedulePriceID } from '@shared/domain/monitor/schedule-price'
import { listModels } from '@shared/control/resources/models'
import { pagePath } from '@shared/routing/page-routes'

import { useAppServices } from '../../app/services'
import { useT } from '../../app/i18n'
import { useModelProbe } from '../models/use-model-probe'
import type { SchedulePanelProps } from './SchedulePanel'
import type { SchedulePanelViewModel } from './SchedulePanelView'

function queryErrorMessage(error: unknown, fallback: string): string {
  return error ? (error instanceof Error && error.message ? error.message : fallback) : ''
}

function probeDisabledTargets(
  targets: ModelProbeTargetDto[],
  groups: ModelRouteScheduleDetailDto['groups'] | undefined,
  shouldBlockUnresolved: boolean,
  unresolved: boolean,
): number[] {
  return targets
    .filter((target) => {
      const group = groups?.find((candidate) => candidate.group_id === target.group_id)
      return shouldBlockUnresolved && (unresolved || !group) ? true : group?.enabled === false
    })
    .map((target) => target.group_id)
}

async function resolveAndOpenPrice({
  apiClient,
  detail,
  selectedModel,
  groupID,
  modelID,
  generation,
  isStale,
  fallbackLabel,
  onOpenPrice,
  onError,
}: {
  apiClient: Parameters<typeof listModels>[0]
  detail: ModelRouteScheduleDetailDto | undefined
  selectedModel: string
  groupID: number
  modelID: string
  generation: number
  isStale: (generation: number, model: string) => boolean
  fallbackLabel: string
  onOpenPrice: (priceID: number) => void
  onError: (message: string) => void
}): Promise<void> {
  const group = detail?.groups.find((candidate) => candidate.group_id === groupID)
  if (!group || selectedModel === '') return
  const priceID = await resolveSchedulePriceID(
    { clientModel: selectedModel, channelID: group.channel_id, upstreamModelID: modelID },
    async (page) => {
      const result = await listModels(apiClient, {
        group_status: 'all',
        pricing_status: 'all',
        q: selectedModel,
        page,
        page_size: 10,
      })
      return {
        items: result.items,
        pagination: {
          page: result.pagination.page,
          total_pages: result.pagination.total_pages,
        },
      }
    },
  )
  if (isStale(generation, selectedModel)) return
  if (priceID === undefined) {
    onError(fallbackLabel)
    return
  }
  onOpenPrice(priceID)
}

export function useSchedulePanelModel({
  externalModel = '',
  labels = {},
  onChangeContext,
  onSaved,
  onRecovered,
  onOpenPrice: notifyOpenPrice,
}: SchedulePanelProps): SchedulePanelViewModel {
  const { apiClient } = useAppServices()
  const navigate = useNavigate()
  const t = useT()
  // Keep the current detail mounted until the navigation guard accepts the switch.
  const selectedModel = externalModel
  const [search, setSearch] = useState('')
  const [selectorOpen, setSelectorOpen] = useState(false)
  const modelListID = useId()
  const modelOptionsRef = useRef<HTMLDivElement>(null)
  const [priceError, setPriceError] = useState('')
  const [priceTarget, setPriceTarget] = useState<{ groupID: number; modelID: string } | undefined>(
    undefined,
  )
  const priceTargetRef = useRef<{ groupID: number; modelID: string } | undefined>(undefined)
  const priceGeneration = useRef(0)
  useEffect(
    () => () => {
      priceGeneration.current += 1
    },
    [],
  )
  const latestModel = useRef(externalModel)
  useLayoutEffect(() => {
    latestModel.current = externalModel
  }, [externalModel])

  const indexQuery = useQuery(modelRouteScheduleIndexQueryOptions(apiClient))
  const indexItems = indexQuery.data?.items ?? []
  const selectedIndexItem = indexItems.find((item) => item.external_model === selectedModel)
  const detailRequest = selectedIndexItem
    ? {
        protocol: selectedIndexItem.protocol,
        external_model: selectedModel,
        operation: selectedIndexItem.operation,
      }
    : undefined
  const detailQuery = useQuery(modelRouteScheduleDetailQueryOptions(apiClient, detailRequest))
  const searchKeywords = search.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const filteredModels = indexItems.filter((item) => {
    if (searchKeywords.length === 0) return true
    const haystack = item.external_model.toLowerCase()
    return searchKeywords.every((keyword) => haystack.includes(keyword))
  })
  const indexError = queryErrorMessage(indexQuery.error, labels.indexFailed ?? '')
  const detailError = queryErrorMessage(detailQuery.error, labels.detailFailed ?? '')

  function setModel(value: string): void {
    setSelectorOpen(false)
    setSearch('')
    priceGeneration.current += 1

    onChangeContext({ externalModel: value || undefined })
  }

  async function openPrice(groupID: number, modelID: string): Promise<void> {
    const generation = ++priceGeneration.current
    const requestedModel = selectedModel
    priceTargetRef.current = { groupID, modelID }
    setPriceTarget({ groupID, modelID })
    setPriceError('')
    await resolveAndOpenPrice({
      apiClient,
      detail: detailQuery.data,
      selectedModel,
      groupID,
      modelID,
      generation,
      isStale: (activeGeneration, model) =>
        activeGeneration !== priceGeneration.current || latestModel.current !== model,
      fallbackLabel: labels.detailFailed ?? '',
      onOpenPrice: notifyOpenPrice,
      onError: setPriceError,
    }).catch((error: unknown) => {
      if (generation === priceGeneration.current && latestModel.current === requestedModel) {
        setPriceError(error instanceof Error ? error.message : (labels.detailFailed ?? ''))
      }
    })
  }

  async function refreshIndex(): Promise<void> {
    await indexQuery.refetch()
  }

  async function refreshDetail(): Promise<void> {
    if (detailRequest) await detailQuery.refetch()
    await indexQuery.refetch()
  }

  async function refreshAll(): Promise<void> {
    await Promise.all([indexQuery.refetch(), detailQuery.refetch()])
  }

  async function handleSaved(revision: number, clearDrafts: boolean): Promise<void> {
    onSaved(revision, clearDrafts)
    await refreshAll()
  }

  async function handleRecovered(groupID: number, entryID: string): Promise<void> {
    onRecovered(groupID, entryID)
    await refreshAll()
  }

  const probe = useModelProbe()
  const [probeContext, setProbeContext] =
    useState<Parameters<typeof modelRouteScheduleDetailQueryOptions>[1]>()
  const historicalProbe =
    probeContext !== undefined && probeContext.external_model !== selectedModel
  const probeDetailQuery = useQuery(
    modelRouteScheduleDetailQueryOptions(
      apiClient,
      probe.open && historicalProbe ? probeContext : undefined,
    ),
  )
  const probeGroups = historicalProbe ? probeDetailQuery.data?.groups : detailQuery.data?.groups
  const unresolvedProbe = probeDetailQuery.isFetching || probeDetailQuery.isError
  const extraDisabledGroupIds = probeDisabledTargets(
    probe.targets,
    probeGroups,
    historicalProbe,
    unresolvedProbe,
  )
  const probeDisabledGroupIds = [...new Set([...probe.disabledGroupIds, ...extraDisabledGroupIds])]

  function probeRow(groupID: number, modelID: string, disabled: boolean): void {
    setProbeContext(detailRequest)
    void probe.start([{ group_id: groupID, model: modelID }], {
      disabledGroupIds: disabled ? [groupID] : [],
    })
  }

  function probeRows(targets: ModelProbeTargetDto[], disabledGroupIds: number[]): void {
    setProbeContext(detailRequest)
    void probe.start(targets, { disabledGroupIds })
  }

  function viewProbeLog(logID: string): void {
    void navigate({ to: pagePath('logs'), search: { selected_request_id: logID } })
  }

  function moveModelFocus(event: KeyboardEvent<HTMLElement>, currentIndex = -1): void {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    const options = modelOptionsRef.current?.querySelectorAll<HTMLButtonElement>(
      '[data-schedule-model-option]',
    )
    if (!options?.length) return
    const nextIndex =
      currentIndex === -1
        ? event.key === 'ArrowDown'
          ? 0
          : options.length - 1
        : Math.max(
            0,
            Math.min(options.length - 1, currentIndex + (event.key === 'ArrowDown' ? 1 : -1)),
          )
    options[nextIndex]?.focus()
  }

  return {
    t,
    selectedModel,
    selectedIndexItem,
    indexItems,
    filteredModels,
    indexPending: indexQuery.isPending,
    indexError,
    detailData: detailQuery.data,
    detailRequest,
    detailPending: detailQuery.isPending,
    detailError,
    detailRefetchError: detailQuery.isRefetchError,
    modelListID,
    modelOptionsRef,
    selectorOpen,
    search,
    priceError,
    priceTarget,
    probe,
    probeDisabledGroupIds,
    setSelectorOpen,
    setSearch,
    setModel,
    refreshIndex: () => void refreshIndex(),
    refreshDetail: () => void refreshDetail(),
    moveModelFocus,
    retryPrice: () => {
      if (priceTargetRef.current) {
        void openPrice(priceTargetRef.current.groupID, priceTargetRef.current.modelID)
      }
    },
    viewProbeLog,
    handleSaved: (revision, clearDrafts) => void handleSaved(revision, clearDrafts),
    handleRecovered: (groupID, entryID) => void handleRecovered(groupID, entryID),
    probeRow,
    probeRows,
    openPrice: (groupID, modelID) => void openPrice(groupID, modelID),
  }
}
