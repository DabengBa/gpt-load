import * as stylex from '@stylexjs/stylex'
import { Button, CheckboxInput, Dialog, DialogHeader, Layout, LayoutContent, LayoutFooter, IconButton, Icon, Text } from '@astryxdesign/core'
import { useQueryClient } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { useEffect, useRef, useState } from 'react'
import { Trash2 } from 'lucide-react'

import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import {
  clearGroupResourceCaches,
  deleteGroup,
  isGroupInUseData,
  type AccessKeyReferenceDto,
} from '@shared/control/resources/groups'
import { ApiError, RequestCancelledError } from '@shared/http/errors'
import { pagePath } from '@shared/routing/page-routes'

import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { InlineNotice } from '../../../components/InlineNotice'
import { GroupInUseFeedback } from './GroupInUseFeedback'

interface DeleteRequestContext {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  queryClient: ReturnType<typeof useQueryClient>
  navigate: ReturnType<typeof useNavigate>
  t: ReturnType<typeof useT>
  groupId: number
  groupName: string
  context: 'detail' | 'list'
  signal: AbortSignal
  onDeleted?: () => void
  close: () => void
  setReferences: (refs: AccessKeyReferenceDto[]) => void
  setGenericError: () => void
  setPending: (pending: boolean) => void
}

async function runGroupDeletion(ctx: DeleteRequestContext): Promise<void> {
  const { apiClient, queryClient, navigate, groupId, context, signal } = ctx
  try {
    await deleteGroup(apiClient, groupId, signal)
    ctx.onDeleted?.()
    ctx.close()
    if (context === 'detail') {
      // Leave the deleted detail before cache removal or refetch can delay navigation.
      try {
        await navigate({ to: pagePath('groups'), replace: true, ignoreBlocker: true })
      } catch {
        window.location.replace(pagePath('groups'))
      }
    }
    clearGroupResourceCaches(queryClient, groupId)
    await applyInvalidationPlan(queryClient, mutationInvalidationPlans.group.delete)
  } catch (error: unknown) {
    if (error instanceof RequestCancelledError) return
    if (
      error instanceof ApiError &&
      error.code === 'GROUP_IN_USE' &&
      isGroupInUseData(error.data)
    ) {
      ctx.setReferences(error.data.access_keys)
    } else {
      ctx.setGenericError()
    }
  } finally {
    ctx.setPending(false)
  }
}

const styles = stylex.create({
  body: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
})

/**
 * Group delete confirmation — the Astryx counterpart of classic
 * GroupDeleteDialog. Owns its trigger button (classic trigger slot inverts to
 * this plain secondary button in the save bar).
 */
export function GroupDeleteDialog({
  groupId,
  groupName,
  disabled = false,
  context = 'detail',
  onDeleted,
  onPendingChange,
}: {
  groupId: number
  groupName: string
  disabled?: boolean
  context?: 'detail' | 'list'
  onDeleted?: () => void
  onPendingChange?: (pending: boolean) => void
}) {
  const t = useT()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const [open, setOpen] = useState(false)
  const [confirmedTarget, setConfirmedTarget] = useState<{ id: number; name: string } | null>(null)
  const confirmed = confirmedTarget?.id === groupId && confirmedTarget.name === groupName
  const confirmationRef = useRef<HTMLInputElement | null>(null)
  const [pending, setPending] = useState(false)
  const [genericError, setGenericError] = useState(false)
  const [references, setReferences] = useState<AccessKeyReferenceDto[]>([])
  const controllerRef = useRef<AbortController | undefined>(undefined)

  useEffect(() => {
    if (!open) return
    const frame = requestAnimationFrame(() => confirmationRef.current?.focus())
    return () => cancelAnimationFrame(frame)
  }, [open])

  useEffect(() => () => controllerRef.current?.abort(), [])

  function setDialogOpen(value: boolean): void {
    if ((pending || disabled) && !value) return
    if (disabled && value) return
    setOpen(value)
    if (value) {
      setGenericError(false)
      setReferences([])
    } else {
      setConfirmedTarget(null)
    }
  }

  async function confirmDelete(): Promise<void> {
    if (!confirmed || pending || disabled) return
    updatePending(true)
    setGenericError(false)
    setReferences([])
    const controller = new AbortController()
    controllerRef.current = controller
    await runGroupDeletion({
      apiClient,
      queryClient,
      navigate,
      t,
      groupId,
      groupName,
      context,
      signal: controller.signal,
      onDeleted,
      close: () => {
        setOpen(false)
        setConfirmedTarget(null)
      },
      setReferences,
      setGenericError: () => setGenericError(true),
      setPending: () => {
        if (controllerRef.current === controller) controllerRef.current = undefined
        updatePending(false)
      },
    })
  }

  function updatePending(next: boolean): void {
    setPending(next)
    onPendingChange?.(next)
  }

  return (
    <>
      {context === 'list' ? (
        <IconButton
          variant="ghost"
          size="sm"
          isDisabled={disabled}
          label={t('group.settings.delete.open')}
          icon={<Icon icon={Trash2} size="sm" />}
          onClick={() => setDialogOpen(true)}
        />
      ) : (
        <Button
          variant="destructive"
          size="sm"
          isDisabled={disabled}
          label={t('group.settings.delete.open')}
          onClick={() => setDialogOpen(true)}
        />
      )}
      <Dialog isOpen={open} onOpenChange={setDialogOpen} width={440}>
        <Layout
          header={
            <DialogHeader
              title={t('group.settings.delete.title', { name: groupName })}
              onOpenChange={setDialogOpen}
              hasDivider
            />
          }
          content={
            <LayoutContent isScrollable>
              <Text as="div" type="inherit" display="block" xstyle={styles.body}>
                <CheckboxInput
                  ref={confirmationRef}
                  label={t('group.settings.delete.confirmPermanent')}
                  value={confirmed}
                  onChange={(checked) =>
                    setConfirmedTarget(checked ? { id: groupId, name: groupName } : null)
                  }
                  isDisabled={pending}
                />
                {references.length > 0 ? (
                  <GroupInUseFeedback references={references} />
                ) : genericError ? (
                  <InlineNotice tone="danger">{t('group.settings.delete.failed')}</InlineNotice>
                ) : null}
              </Text>
            </LayoutContent>
          }
          footer={
            <LayoutFooter hasDivider>
              <Button
                variant="secondary"
                size="sm"
                label={t('group.settings.delete.cancel')}
                isDisabled={pending}
                onClick={() => setDialogOpen(false)}
              />
              <Button
                variant="destructive"
                size="sm"
                label={t('group.settings.delete.confirm')}
                isDisabled={!confirmed || disabled}
                isLoading={pending}
                onClick={() => void confirmDelete()}
              />
            </LayoutFooter>
          }
        />
      </Dialog>
    </>
  )
}
