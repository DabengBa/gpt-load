import {
  Banner,
  Button,
  EmptyState,
  Heading,
  Icon,
  Layout,
  LayoutContent,
  LayoutFooter,
  Skeleton,
  Spinner,
  Stack,
  Text,
  VStack,
} from '@astryxdesign/core'
import { useQuery, type UseQueryResult } from '@tanstack/react-query'
import { useRouterState } from '@tanstack/react-router'
import { TriangleAlert } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode, type RefObject } from 'react'

import {
  groupModelsQueryOptions,
  groupSettingsQueryOptions,
  groupSummaryQueryOptions,
} from '@shared/control/resources/groups'
import { credentialQueryOptions } from '@shared/control/resources/credentials'
import { pagePath } from '@shared/routing/page-routes'
import { parsePositiveId } from '@shared/routing/group-detail-route'

import { useStableLoading } from '../../app/collection-loading'
import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { useAppServices } from '../../app/services'
import { ContentPanel } from '../../components/ContentPanel'
import { GroupCredentialsTab } from './credentials/GroupCredentialsTab'
import { GroupSettingsTab } from './settings/GroupSettingsTab'
import { GroupModelsTab } from './models/GroupModelsTab'
import { GroupHeader } from './GroupHeader'
import { GroupUnifiedSaveBar } from './GroupUnifiedSaveBar'
import { GroupDeleteDialog } from './settings/GroupDeleteDialog'
import type {
  GroupSettingsEditorHandle,
  GroupEditorState,
  GroupModelsEditorHandle,
} from './editor-handles'
import type { GroupSummaryDto } from '@shared/control/types'

const idleEditorState: GroupEditorState = {
  dirty: false,
  pending: false,
  error: '',
  saved: false,
}

function InvalidGroupIdView({ t }: { t: ReturnType<typeof useT> }) {
  return (
    <Stack direction="vertical" gap={3} role="alert">
      <Heading level={1} id="group-detail-title">
        {t('group.invalidTitle')}
      </Heading>
      <Text as="p" type="body" color="secondary" display="block">
        {t('group.invalidDescription')}
      </Text>
      <RouteLink to={pagePath('groups')}>{t('group.backToGroups')}</RouteLink>
    </Stack>
  )
}

function SummaryRefreshing({ t }: { t: ReturnType<typeof useT> }) {
  return (
    <Stack direction="horizontal" align="center" role="status" aria-label={t('group.loading')}>
      <Spinner size="sm" />
    </Stack>
  )
}

function GroupLoadError({ t, onRetry }: { t: ReturnType<typeof useT>; onRetry: () => void }) {
  return (
    <Stack direction="vertical" role="alert">
      <EmptyState
        title={t('group.loadFailed')}
        icon={<Icon icon={TriangleAlert} size="md" />}
        actions={
          <Button variant="secondary" size="sm" label={t('common.retry')} onClick={onRetry} />
        }
      />
    </Stack>
  )
}

function GroupStaleBanner({ t, onRetry }: { t: ReturnType<typeof useT>; onRetry: () => void }) {
  return (
    <Banner
      status="warning"
      role="status"
      title={t('group.stale')}
      endContent={
        <Button variant="secondary" size="sm" label={t('common.retry')} onClick={onRetry} />
      }
    />
  )
}

type SummaryQuery = UseQueryResult<GroupSummaryDto, Error>

function summaryRefreshing(summaryQuery: SummaryQuery): boolean {
  return summaryQuery.data !== undefined && summaryQuery.isFetching
}

function SummaryBody({
  summaryQuery,
  initialLoading,
  t,
  panels,
}: {
  summaryQuery: SummaryQuery
  initialLoading: boolean
  t: ReturnType<typeof useT>
  panels: ReactNode
}) {
  if (summaryQuery.isPending || initialLoading) {
    return (
      <Stack direction="vertical" role="status" aria-label={t('group.loading')}>
        <Skeleton height={220} radius={2} />
      </Stack>
    )
  }
  if (summaryQuery.isError && !summaryQuery.data) {
    return (
      <GroupLoadError
        t={t}
        onRetry={() => {
          void summaryQuery.refetch()
        }}
      />
    )
  }
  if (!summaryQuery.data) return null
  return (
    <>
      {summaryQuery.isError && (
        <GroupStaleBanner
          t={t}
          onRetry={() => {
            void summaryQuery.refetch()
          }}
        />
      )}
      <GroupHeader group={summaryQuery.data} />
      {panels}
    </>
  )
}

interface DetailPanelsProps {
  groupId: number
  groupName: string
  channelId: string
  scheduleChannelId: string
  enabled: boolean
  hasSettingsData: boolean
  settingsState: GroupEditorState
  modelsState: GroupEditorState
  deletePending: boolean
  combinedPending: boolean
  settingsEditorRef: RefObject<GroupSettingsEditorHandle | null>
  modelsEditorRef: RefObject<GroupModelsEditorHandle | null>
  onSettingsStateChange: (state: GroupEditorState) => void
  onModelsStateChange: (state: GroupEditorState) => void
  onDeletePendingChange: (pending: boolean) => void
}

function DetailPanels({
  groupId,
  groupName,
  channelId,
  scheduleChannelId,
  enabled,
  hasSettingsData,
  settingsState,
  modelsState,
  deletePending,
  combinedPending,
  settingsEditorRef,
  modelsEditorRef,
  onSettingsStateChange,
  onModelsStateChange,
  onDeletePendingChange,
}: DetailPanelsProps) {
  const deleteDisabled =
    settingsState.dirty ||
    modelsState.dirty ||
    settingsState.pending ||
    modelsState.pending ||
    deletePending ||
    combinedPending
  return (
    <>
      <ContentPanel>
        <GroupSettingsTab
          ref={settingsEditorRef}
          key={`settings-${groupId}`}
          groupId={groupId}
          unified
          blocked={deletePending || combinedPending}
          onStateChange={onSettingsStateChange}
          advancedFooter={
            <GroupDeleteDialog
              groupId={groupId}
              groupName={groupName}
              disabled={deleteDisabled}
              onPendingChange={onDeletePendingChange}
            />
          }
        />
      </ContentPanel>
      <ContentPanel>
        <GroupCredentialsTab key={`credentials-${groupId}`} groupId={groupId} />
      </ContentPanel>
      <ContentPanel>
        <GroupModelsTab
          ref={modelsEditorRef}
          key={`models-${groupId}`}
          groupId={groupId}
          channelId={channelId}
          scheduleChannelId={scheduleChannelId}
          enabled={enabled}
          unified
          blocked={deletePending || combinedPending}
          onStateChange={onModelsStateChange}
        />
      </ContentPanel>
      {/* Unified-mode portal target: GroupSettingsTab portals its advanced
          section here via createPortal. Contractual id. */}
      <ContentPanel hidden={!hasSettingsData}>
        <Stack id="group-settings-advanced-target" />
      </ContentPanel>
    </>
  )
}

export function GroupDetailView() {
  const t = useT()
  const { apiClient, queryClient } = useAppServices()
  const { id } = useRouterState({
    select: (state) => ({
      id: (state.matches.at(-1)?.params as { id?: string } | undefined)?.id,
    }),
  })
  const groupId = parsePositiveId(id)
  const summaryQuery = useQuery(groupSummaryQueryOptions(apiClient, groupId))
  // The summary omits the enabled flag, so the models tab reads it from the
  // settings query (same cache entry the settings tab prefetches).
  const settingsQuery = useQuery(groupSettingsQueryOptions(apiClient, groupId))
  const initialLoading = useStableLoading(summaryQuery.isPending && summaryQuery.data === undefined)
  const [settingsState, setSettingsState] = useState<GroupEditorState>(idleEditorState)
  const [modelsState, setModelsState] = useState<GroupEditorState>(idleEditorState)
  const [deletePending, setDeletePending] = useState(false)
  const [combinedPending, setCombinedPending] = useState(false)
  const settingsEditorRef = useRef<GroupSettingsEditorHandle>(null)
  const modelsEditorRef = useRef<GroupModelsEditorHandle>(null)

  // Warm the tab queries as soon as the id resolves — classic prefetches on
  // the same immediate groupId watch.
  useEffect(() => {
    if (groupId === undefined) return
    void Promise.allSettled([
      queryClient.prefetchQuery(credentialQueryOptions(apiClient, groupId)),
      queryClient.prefetchQuery(groupModelsQueryOptions(apiClient, groupId)),
      queryClient.prefetchQuery(groupSettingsQueryOptions(apiClient, groupId)),
    ])
  }, [groupId, apiClient, queryClient])

  if (groupId === undefined) {
    return (
      <Stack as="section" direction="vertical" gap={4} padding={4} aria-labelledby="group-detail-title">
        <InvalidGroupIdView t={t} />
      </Stack>
    )
  }

  const summary = summaryQuery.data
  const panels = summary ? (
    <DetailPanels
      groupId={groupId}
      groupName={summary.name}
      channelId={summary.channel_id}
      scheduleChannelId={settingsState.channelId ?? summary.channel_id}
      enabled={settingsQuery.data?.enabled ?? true}
      hasSettingsData={settingsQuery.data !== undefined}
      settingsState={settingsState}
      modelsState={modelsState}
      deletePending={deletePending}
      combinedPending={combinedPending}
      settingsEditorRef={settingsEditorRef}
      modelsEditorRef={modelsEditorRef}
      onSettingsStateChange={setSettingsState}
      onModelsStateChange={setModelsState}
      onDeletePendingChange={setDeletePending}
    />
  ) : null
  const showUnifiedSaveBar =
    summary !== undefined &&
    (settingsState.dirty ||
      modelsState.dirty ||
      settingsState.pending ||
      modelsState.pending ||
      combinedPending ||
      Boolean(settingsState.error || modelsState.error))

  return (
    <VStack height="calc(100dvh - 64px)" width="100%">
      <Layout
        height="fill"
        content={
          <LayoutContent isScrollable>
            <Stack
              as="section"
              direction="vertical"
              gap={4}
              padding={4}
              aria-labelledby="group-detail-title"
            >
              {summaryRefreshing(summaryQuery) && <SummaryRefreshing t={t} />}
              <SummaryBody
                summaryQuery={summaryQuery}
                initialLoading={initialLoading}
                t={t}
                panels={panels}
              />
            </Stack>
          </LayoutContent>
        }
        footer={
          showUnifiedSaveBar ? (
            <LayoutFooter hasDivider padding={2}>
              <GroupUnifiedSaveBar
                groupId={groupId}
                settingsState={settingsState}
                modelsState={modelsState}
                settingsEditorRef={settingsEditorRef}
                modelsEditorRef={modelsEditorRef}
                combinedPending={combinedPending}
                onCombinedPendingChange={setCombinedPending}
              />
            </LayoutFooter>
          ) : undefined
        }
      />
    </VStack>
  )
}
