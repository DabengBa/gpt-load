import * as stylex from '@stylexjs/stylex'
import { motionStyles } from '../../theme/motion.styles'
import { Button, EmptyState, Skeleton, Icon, Heading, Text, Stack } from '@astryxdesign/core'
import { useQuery, type UseQueryResult } from '@tanstack/react-query'
import { useRouterState } from '@tanstack/react-router'
import { RefreshCw, TriangleAlert } from 'lucide-react'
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

const styles = stylex.create({
  page: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    width: '100%',
    minWidth: 0,
    marginInline: 'auto',
    alignContent: 'start',
    gap: 'var(--space-4)',
    paddingTop: 'var(--stage-padding-top)',
    paddingBottom: {
      default: 'var(--stage-padding-bottom)',
    },
    paddingInline: {
      default: 'var(--stage-padding-inline)',
      '@media (max-width: 680px)': 'var(--stage-padding-inline-compact)',
    },
  },
  invalid: {
    display: 'grid',
    maxWidth: '640px',
    gap: 'var(--space-3)',
  },
  invalidHeading: {
    margin: 0,
  },
  invalidText: {
    margin: 0,
    color: 'var(--color-text-muted)',
  },
  credentials: {
    display: 'grid',
    gridTemplateColumns: {
      default: 'auto minmax(0, 1fr)',
      '@media (max-width: 640px)': 'minmax(0, 1fr)',
    },
    alignItems: 'center',
    columnGap: 'var(--space-3)',
    rowGap: '8px',
    borderTopWidth: '1px',
    borderTopStyle: 'solid',
    borderTopColor: 'var(--color-border-subtle)',
    paddingTop: 'var(--space-2)',
    paddingBottom: 'var(--space-2)',
  },
  credentialList: {
    display: 'grid',
    minWidth: 0,
    gridColumn: { default: '2', '@media (max-width: 640px)': '1' },
    gap: 6,
  },
  credentialRow: {
    display: 'flex',
    minWidth: 0,
    alignItems: 'flex-end',
    gap: 'var(--space-3)',
    flexWrap: { default: 'nowrap', '@media (max-width: 520px)': 'wrap' },
  },
  credentialField: {
    display: 'grid',
    minWidth: 0,
    flexGrow: 1,
    gap: 4,
  },
  credentialFieldLabel: {
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  credentialFieldInput: {
    width: '100%',
    minHeight: 'var(--control-md)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-control)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface)',
    color: 'var(--color-text)',
    paddingTop: 0,
    paddingBottom: 0,
    paddingInline: 'var(--space-3)',
    fontFamily: 'var(--font-mono)',
    fontSize: 'inherit',
  },
  credentialRowEnd: {
    flexShrink: 0,
    marginBottom: '1px',
  },
  credentialHeading: {
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--title-section)',
    fontWeight: 650,
  },
  empty: {
    gridColumn: { default: '2', '@media (max-width: 640px)': '1' },
    margin: 0,
    color: 'var(--color-text-muted)',
    fontSize: 'var(--text-sm)',
  },
  staleBanner: {
    display: 'flex',
    alignItems: 'center',
    gap: 'var(--space-2)',
    color: 'var(--color-warning)',
    fontSize: 'var(--text-sm)',
  },
  advancedPanel: {
    display: { default: 'block', ':has(#group-settings-advanced-target:empty)': 'none' },
  },

  refreshing: {
    color: 'var(--color-text-faint)',
  },
})

function InvalidGroupIdView({ t }: { t: ReturnType<typeof useT> }) {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.invalid} role="alert">
      <Heading level={1} id="group-detail-title" xstyle={styles.invalidHeading}>
        {t('group.invalidTitle')}
      </Heading>
      <Text as="p" display="block" xstyle={styles.invalidText}>
        {t('group.invalidDescription')}
      </Text>
      <RouteLink to={pagePath('groups')}>{t('group.backToGroups')}</RouteLink>
    </Text>
  )
}

function SummaryRefreshing({ t }: { t: ReturnType<typeof useT> }) {
  return (
    <Text as="div" type="inherit" display="block" role="status" aria-label={t('group.loading')} xstyle={styles.refreshing}>
      <Icon icon={RefreshCw} size="xsm" xstyle={motionStyles.spin} />
    </Text>
  )
}

function GroupLoadError({ t, onRetry }: { t: ReturnType<typeof useT>; onRetry: () => void }) {
  return (
    <Text as="div" type="inherit" display="block" role="alert">
      <EmptyState
        title={t('group.loadFailed')}
        icon={<Icon icon={TriangleAlert} size="md" />}
        actions={
          <Button variant="secondary" size="sm" label={t('common.retry')} onClick={onRetry} />
        }
      />
    </Text>
  )
}

function GroupStaleBanner({ t, onRetry }: { t: ReturnType<typeof useT>; onRetry: () => void }) {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.staleBanner} role="status">
      <Icon icon={TriangleAlert} size="xsm" />
      <Text as="span" type="inherit">{t('group.stale')}</Text>
      <Button variant="secondary" size="sm" label={t('common.retry')} onClick={onRetry} />
    </Text>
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
      <Text as="div" type="inherit" display="block" role="status" aria-label={t('group.loading')}>
        <Skeleton height={220} radius={2} />
      </Text>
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
  settingsState: GroupEditorState
  modelsState: GroupEditorState
  deletePending: boolean
  combinedPending: boolean
  settingsEditorRef: RefObject<GroupSettingsEditorHandle | null>
  modelsEditorRef: RefObject<GroupModelsEditorHandle | null>
  onSettingsStateChange: (state: GroupEditorState) => void
  onModelsStateChange: (state: GroupEditorState) => void
  onDeletePendingChange: (pending: boolean) => void
  onCombinedPendingChange: (pending: boolean) => void
}

function DetailPanels({
  groupId,
  groupName,
  channelId,
  scheduleChannelId,
  enabled,
  settingsState,
  modelsState,
  deletePending,
  combinedPending,
  settingsEditorRef,
  modelsEditorRef,
  onSettingsStateChange,
  onModelsStateChange,
  onDeletePendingChange,
  onCombinedPendingChange,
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
      <Text as="div" type="inherit" display="block" xstyle={styles.advancedPanel}>
        <ContentPanel>
          <Stack id="group-settings-advanced-target" />
        </ContentPanel>
      </Text>
      <GroupUnifiedSaveBar
        groupId={groupId}
        settingsState={settingsState}
        modelsState={modelsState}
        settingsEditorRef={settingsEditorRef}
        modelsEditorRef={modelsEditorRef}
        combinedPending={combinedPending}
        onCombinedPendingChange={onCombinedPendingChange}
      />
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
      <section {...stylex.props(styles.page)} aria-labelledby="group-detail-title">
        <InvalidGroupIdView t={t} />
      </section>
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
      settingsState={settingsState}
      modelsState={modelsState}
      deletePending={deletePending}
      combinedPending={combinedPending}
      settingsEditorRef={settingsEditorRef}
      modelsEditorRef={modelsEditorRef}
      onSettingsStateChange={setSettingsState}
      onModelsStateChange={setModelsState}
      onDeletePendingChange={setDeletePending}
      onCombinedPendingChange={setCombinedPending}
    />
  ) : null
  return (
    <section {...stylex.props(styles.page)} aria-labelledby="group-detail-title">
      {summaryRefreshing(summaryQuery) && <SummaryRefreshing t={t} />}
      <SummaryBody
        summaryQuery={summaryQuery}
        initialLoading={initialLoading}
        t={t}
        panels={panels}
      />
    </section>
  )
}
