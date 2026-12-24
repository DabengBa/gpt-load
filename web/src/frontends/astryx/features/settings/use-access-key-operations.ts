import { withCleanup } from './async-cleanup'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'

import { accessKeyResources } from '@shared/control/resources/access-keys'
import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import type { AccessKeyDto } from '@shared/control/types'
import type { PendingAccessKeyCreateOperation } from '@shared/domain/access-keys/access-key-create-operation'
import type { PendingAccessKeyEditOperation } from '@shared/domain/access-keys/access-key-edit-operation'
import type { PendingAccessKeyRotateOperation } from '@shared/domain/access-keys/access-key-rotate-operation'
import type { MessageId } from '@shared/i18n/message-ids'
import { serializeSettingsRouteQuery } from '@shared/routing/settings-route'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { useAccessKeyStatus } from './use-access-key-status'

interface AccessKeyOperationInputs {
  accessKeysQuery: Pick<
    ReturnType<
      typeof import('./use-access-key-collection').useAccessKeyCollection
    >['accessKeysQuery'],
    'isPlaceholderData'
  >
  filters: ReturnType<
    typeof import('./use-access-key-collection').useAccessKeyCollection
  >['filters']
  drawerRoute: ReturnType<
    typeof import('./use-access-key-collection').useAccessKeyCollection
  >['drawerRoute']
  data: ReturnType<typeof import('./use-access-key-collection').useAccessKeyCollection>['data']
  pathname: ReturnType<
    typeof import('./use-access-key-collection').useAccessKeyCollection
  >['pathname']
  credentialsActive: ReturnType<
    typeof import('./use-access-key-collection').useAccessKeyCollection
  >['credentialsActive']
  settingsPath: ReturnType<
    typeof import('./use-access-key-collection').useAccessKeyCollection
  >['settingsPath']
  navigateCollection: ReturnType<
    typeof import('./use-access-key-collection').useAccessKeyCollection
  >['navigateCollection']
  setDrawerRoute: ReturnType<
    typeof import('./use-access-key-collection').useAccessKeyCollection
  >['setDrawerRoute']
}

export function useAccessKeyOperations({
  accessKeysQuery,
  filters,
  drawerRoute,
  data,
  pathname,
  credentialsActive,
  settingsPath,
  navigateCollection,
  setDrawerRoute,
}: AccessKeyOperationInputs) {
  const t = useT()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const { toast, unsavedChanges } = useAppServices()

  const [createOperation, setCreateOperation] = useState<PendingAccessKeyCreateOperation | null>(
    null,
  )
  const [editOperation, setEditOperation] = useState<PendingAccessKeyEditOperation | null>(null)
  const [rotateOperation, setRotateOperation] = useState<PendingAccessKeyRotateOperation | null>(
    null,
  )
  const { pendingStatusIDs, toggleStatus } = useAccessKeyStatus()
  const [deletionAnnouncement, setDeletionAnnouncement] = useState('')
  const restoreFocusRef = useRef<HTMLElement | null>(null)
  const viewRootRef = useRef<HTMLDivElement | null>(null)
  const mountedRef = useRef(true)

  // Selected-item resolution is fully derived from (route, data, pending ops) —
  // the classic `selected` ref only ever mirrors those inputs. The auto-close
  // below is navigation-only, so it stays a pure side effect.
  const selected = useMemo<AccessKeyDto | null>(() => {
    if (drawerRoute === undefined || drawerRoute.mode === 'create') return null
    const id = drawerRoute.accessKeyID
    return (
      data?.items.find((accessKey) => accessKey.id === id) ??
      (editOperation?.base.id === id ? editOperation.base : null) ??
      (rotateOperation?.base.id === id ? rotateOperation.base : null) ??
      null
    )
  }, [drawerRoute, data, editOperation, rotateOperation])

  const isPlaceholder = accessKeysQuery.isPlaceholderData
  useEffect(() => {
    if (pathname !== settingsPath || !credentialsActive) return
    if (drawerRoute === undefined || drawerRoute.mode !== 'edit') return
    if (selected !== null || !data || isPlaceholder) return
    void navigate({
      to: settingsPath,
      search: serializeSettingsRouteQuery('credentials', { collection: filters }),
      replace: true,
      resetScroll: false,
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on resolution inputs
  }, [drawerRoute, selected, data, isPlaceholder, pathname, settingsPath, credentialsActive])

  // Page correction: clamp an out-of-range page to the final valid page.
  const totalPages = data?.pagination.total_pages
  const requestedPage = filters.page
  useEffect(() => {
    if (pathname !== settingsPath || !credentialsActive) return
    if (isPlaceholder || totalPages === undefined) return
    const lastPage = Math.max(1, totalPages)
    if (requestedPage > lastPage) {
      void navigate({
        to: settingsPath,
        search: serializeSettingsRouteQuery('credentials', {
          collection: { ...filters, page: lastPage },
          drawer: drawerRoute,
        }),
        replace: true,
        resetScroll: false,
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on server pagination
  }, [totalPages, requestedPage, isPlaceholder, pathname, settingsPath, credentialsActive])

  useEffect(() => {
    const currentMountedRef = mountedRef
    return () => {
      currentMountedRef.current = false
    }
  }, [])

  const lockedAccessKeyIDs = useMemo<ReadonlySet<number>>(
    () => (rotateOperation ? new Set([rotateOperation.base.id]) : new Set()),
    [rotateOperation],
  )

  function checkCreateOperation(): void {
    if (!createOperation) return
    restoreFocusRef.current = null
    setDrawerRoute({ mode: 'create' })
  }

  function checkEditOperation(): void {
    if (!editOperation) return
    restoreFocusRef.current = null
    setDrawerRoute({ mode: 'edit', accessKeyID: editOperation.base.id })
  }

  function checkRotateOperation(): void {
    if (!rotateOperation) return
    restoreFocusRef.current = null
    setDrawerRoute({ mode: 'edit', accessKeyID: rotateOperation.base.id })
  }

  function createKey(): void {
    restoreFocusRef.current = null
    setDrawerRoute({ mode: 'create' })
  }

  function openKey(accessKey: AccessKeyDto, trigger: HTMLElement): void {
    if (editOperation && editOperation.base.id !== accessKey.id) {
      checkEditOperation()
      return
    }
    if (rotateOperation && rotateOperation.base.id !== accessKey.id) {
      checkRotateOperation()
      return
    }
    restoreFocusRef.current = trigger
    setDrawerRoute({ mode: 'edit', accessKeyID: accessKey.id })
  }

  async function setDrawerOpen(open: boolean): Promise<void> {
    if (open) return
    // Every path reaching this close has already resolved the unsaved
    // question — confirmDiscard inside the drawer, or a completed
    // save/delete mutation. The route blocker reads dirty/blocked through
    // props that lag one commit behind the controller, so bypass the close
    // navigation like classic's live computed does.
    unsavedChanges.bypassNext()
    await withCleanup(
      () => navigateCollection(filters, null),
      () => {
        unsavedChanges.consumeBypass()
      },
    )
    const target = restoreFocusRef.current
    restoreFocusRef.current = null
    // Classic awaits nextTick then focuses — rAF lands after the commit that
    // removed the drawer from the DOM.
    requestAnimationFrame(() => target?.focus())
  }

  async function handleSaved(kind: 'created' | 'updated', name: string): Promise<void> {
    await setDrawerOpen(false)
    toast.show({ message: t(`accessKeys.toast.${kind}` as MessageId, { name }) })
  }

  async function handleDeleted(name: string): Promise<void> {
    setDeletionAnnouncement('')
    restoreFocusRef.current = null
    await setDrawerOpen(false)
    await applyInvalidationPlan(queryClient, mutationInvalidationPlans.accessKey.delete)
    if (!mountedRef.current) return
    setDeletionAnnouncement(t('accessKeys.delete.deletedAnnouncement', { name }))
    toast.show({ message: t('accessKeys.toast.deleted', { name }) })
    requestAnimationFrame(() => {
      const target = viewRootRef.current?.querySelector('button[data-access-key-create]')
      if (target instanceof HTMLButtonElement && target.isConnected) target.focus()
    })
  }

  async function handleCostLimitsReset(name: string): Promise<void> {
    try {
      await applyInvalidationPlan(queryClient, mutationInvalidationPlans.accessKey.reset)
    } catch {
      void queryClient.invalidateQueries({ queryKey: accessKeyResources.collection.queryKey })
    }
    if (mountedRef.current) {
      toast.show({ message: t('accessKeys.toast.reset', { name }) })
    }
  }

  function handleRotated(name: string): void {
    toast.show({ message: t('accessKeys.toast.rotated', { name }) })
  }

  return {
    createOperation,
    setCreateOperation,
    editOperation,
    setEditOperation,
    rotateOperation,
    setRotateOperation,
    pendingStatusIDs,
    toggleStatus,
    selected,
    lockedAccessKeyIDs,
    deletionAnnouncement,
    viewRootRef,
    createKey,
    openKey,
    setDrawerOpen,
    handleSaved,
    handleRotated,
    handleDeleted,
    handleCostLimitsReset,
    checkCreateOperation,
    checkEditOperation,
    checkRotateOperation,
  }
}
