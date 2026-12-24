import * as stylex from '@stylexjs/stylex'
import { Button, TextInput, Icon, Text } from '@astryxdesign/core'
import { useQueryClient } from '@tanstack/react-query'
import { Plus } from 'lucide-react'
import { useEffect, useRef, useState, type RefObject } from 'react'

import type { CredentialItemDto } from '@shared/control/types'
import { cacheCredentialItem, updateCredential } from '@shared/control/resources/credentials'
import {
  importGroupCredentials,
  invalidateGroupSettingsDependents,
} from '@shared/control/resources/groups'
import { controlQueryKeys } from '@shared/control/query-keys'
import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import { createUUID } from '@shared/lib/uuid'
import { InvalidResponseError } from '@shared/http/errors'

import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { InlineNotice } from '../../../components/InlineNotice'
import { GroupCredentialRecord } from './GroupCredentialRecord'

type ApiClient = Parameters<typeof importGroupCredentials>[0]
type QueryClient = ReturnType<typeof useQueryClient>
type Translate = ReturnType<typeof useT>

interface CredentialSubmitContext {
  apiClient: ApiClient
  queryClient: QueryClient
  t: Translate
  groupId: number
  credential: CredentialItemDto | null
  value: string
  controller: AbortController
  operationID: string
  isCurrent: () => boolean
  clearOperationID: () => void
  clearInput: () => void
  stopEditing: () => void
  markSaved: () => void
  setReconcileError: () => void
  setSubmitError: (message: string) => void
  finish: () => void
}

interface ApiKeyEditorViewProps {
  t: ReturnType<typeof useT>
  credential: CredentialItemDto | null
  disabled: boolean
  editing: boolean
  pending: boolean
  error: string
  saved: boolean
  nextCredential: string
  onToggleEditing: () => void
  onCancelEditing: () => void
  onSubmit: () => void
  onCredentialChange: (value: string) => void
  onRestore: (item: CredentialItemDto) => void
  actionRef: RefObject<HTMLButtonElement | null>
}

function ApiKeyEditorView({
  t,
  credential,
  disabled,
  editing,
  pending,
  error,
  saved,
  nextCredential,
  onToggleEditing,
  onCancelEditing,
  onSubmit,
  onCredentialChange,
  onRestore,
  actionRef,
}: ApiKeyEditorViewProps) {
  return (
    <section aria-labelledby="group-credentials-heading" {...stylex.props(styles.root)}>
      <GroupCredentialRecord
        item={credential}
        busy={disabled || pending}
        onRestore={onRestore}
        action={
          <Button
            ref={actionRef}
            variant={credential ? 'secondary' : 'primary'}
            size="sm"
            isDisabled={disabled || pending}
            aria-expanded={editing}
            aria-controls={editing ? 'group-api-key-form' : undefined}
            label={t(
              credential ? 'group.credentials.update.action' : 'group.credentials.configure',
            )}
            icon={credential ? undefined : <Icon icon={Plus} size="sm" />}
            onClick={onToggleEditing}
          />
        }
      />
      {editing && (
        <form
          id="group-api-key-form"
          {...stylex.props(styles.form)}
          onSubmit={(event) => {
            event.preventDefault()
            onSubmit()
          }}
        >
          <TextInput
            containerXstyle={styles.field}
            size="sm"
            label={t('group.credentials.update.inputLabel')}
            isLabelHidden
            hasAutoFocus
            type="password"
            value={nextCredential}
            placeholder={t('group.credentials.update.placeholder')}
            isDisabled={pending}
            autoComplete="new-password"
            hasSpellCheck={false}
            onChange={onCredentialChange}
          />
          <Text as="div" type="inherit" display="block" xstyle={styles.actions}>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              isDisabled={pending}
              label={t('common.cancel')}
              onClick={onCancelEditing}
            />
            <Button
              type="submit"
              size="sm"
              isLoading={pending}
              isDisabled={disabled || !nextCredential.trim()}
              label={
                pending
                  ? t('group.credentials.update.saving')
                  : t('group.credentials.update.submit')
              }
            />
          </Text>
        </form>
      )}
      {error ? (
        <InlineNotice tone="danger" appearance="ledger">
          {error}
        </InlineNotice>
      ) : saved ? (
        <InlineNotice tone="success" appearance="ledger">
          {t('group.credentials.update.succeeded')}
        </InlineNotice>
      ) : null}
    </section>
  )
}

async function reconcileImport(ctx: CredentialSubmitContext): Promise<boolean> {
  const { queryClient, groupId, controller } = ctx
  try {
    await applyInvalidationPlan(
      queryClient,
      mutationInvalidationPlans.group.importCredentials(groupId),
    )
    return true
  } catch {
    if (!controller.signal.aborted) ctx.setReconcileError()
    return false
  }
}

async function configureCredential(ctx: CredentialSubmitContext): Promise<void> {
  const { apiClient, groupId, value, controller, operationID } = ctx
  const result = await importGroupCredentials(
    apiClient,
    groupId,
    { credential: value },
    operationID,
    controller.signal,
  )
  if (!ctx.isCurrent()) return
  if (result.group_id !== groupId) throw new InvalidResponseError()
  ctx.clearInput()
  ctx.stopEditing()
  ctx.clearOperationID()
  await reconcileImport(ctx)
}

async function updateCredentialValue(ctx: CredentialSubmitContext): Promise<void> {
  const { apiClient, queryClient, groupId, credential, value, controller } = ctx
  if (!credential) return
  const result = await updateCredential(
    apiClient,
    groupId,
    credential.credential_id,
    { credential: value },
    controller.signal,
  )
  if (!ctx.isCurrent()) return
  ctx.clearInput()
  try {
    await cacheCredentialItem(queryClient, groupId, result)
  } catch {
    ctx.setReconcileError()
    return
  }
  ctx.markSaved()
  try {
    // The site snapshot (ratio/balance) is derived from the credential, so the
    // settings read must refetch too; its pending status then drives the short
    // poll. Only the cached query is invalidated, so an unsaved draft is kept.
    await Promise.all([
      queryClient.invalidateQueries({
        queryKey: controlQueryKeys.groups.settings(groupId),
        exact: true,
      }),
      invalidateGroupSettingsDependents(queryClient, groupId),
    ])
  } catch {
    ctx.setReconcileError()
  }
}

async function runCredentialSubmission(ctx: CredentialSubmitContext): Promise<void> {
  const { t, credential, controller } = ctx
  try {
    if (!credential) await configureCredential(ctx)
    else await updateCredentialValue(ctx)
  } catch {
    if (controller.signal.aborted || !ctx.isCurrent()) return
    ctx.setSubmitError(
      t(credential ? 'group.credentials.updateFailed' : 'group.credentials.configureFailed'),
    )
  } finally {
    if (ctx.isCurrent()) {
      ctx.finish()
    }
  }
}

const styles = stylex.create({
  root: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-2)',
  },
  form: {
    display: 'flex',
    minWidth: 0,
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'flex-end',
    gap: '8px',
    padding: 'var(--space-2)',
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-sunken)',
  },
  field: {
    minWidth: 0,
    flex: '1 1 220px',
  },
  actions: { display: 'flex', gap: '8px' },
})

export function GroupApiKeyEditor({
  groupId,
  credential,
  disabled = false,
  onRestore,
}: {
  groupId: number
  credential: CredentialItemDto | null
  disabled?: boolean
  onRestore: (item: CredentialItemDto) => void
}) {
  const t = useT()
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()
  const updateControllerRef = useRef<AbortController | undefined>(undefined)
  const configureOperation = useRef<string | undefined>(undefined)
  const actionRef = useRef<HTMLButtonElement>(null)
  const [editing, setEditing] = useState(false)
  const [nextCredential, setNextCredential] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(false)

  function startEditing(): void {
    if (disabled) return
    setError('')
    setSaved(false)
    setEditing(true)
  }

  function stopEditing(): void {
    if (pending) return
    setEditing(false)
    setNextCredential('')
    setError('')
    configureOperation.current = undefined
    actionRef.current?.focus()
  }

  async function submit(): Promise<void> {
    const value = nextCredential.trim()
    if (updateControllerRef.current || pending || disabled) return
    if (!value) {
      setError(t('group.credentials.update.required'))
      setSaved(false)
      return
    }

    const controller = new AbortController()
    updateControllerRef.current = controller
    setPending(true)
    setError('')
    setSaved(false)
    if (!credential && !configureOperation.current) configureOperation.current = createUUID()
    const operationID = configureOperation.current ?? ''
    await runCredentialSubmission({
      apiClient,
      queryClient,
      t,
      groupId,
      credential,
      value,
      controller,
      operationID,
      isCurrent: () => updateControllerRef.current === controller,
      clearOperationID: () => {
        configureOperation.current = undefined
      },
      clearInput: () => setNextCredential(''),
      stopEditing: () => setEditing(false),
      markSaved: () => setSaved(true),
      setReconcileError: () => setError(t('group.credentials.reconcileFailed')),
      setSubmitError: (message) => setError(message),
      finish: () => {
        updateControllerRef.current = undefined
        setPending(false)
      },
    })
  }

  // Classic watch([groupId, credential.secret_version]): reset editing state
  // when the row's identity changes. In-flight aborts are side effects, so they
  // run in an effect keyed on the same signature; the state resets are safe
  // render-time adjustments.
  const watchKey = `${groupId}:${credential?.credential_id ?? ''}:${credential?.secret_version ?? ''}`
  const [lastWatchKey, setLastWatchKey] = useState(watchKey)
  if (lastWatchKey !== watchKey) {
    setLastWatchKey(watchKey)
    setPending(false)
    setEditing(false)
    setNextCredential('')
    setSaved(false)
    setError('')
  }
  useEffect(() => {
    if (lastWatchKey === watchKey) return
    updateControllerRef.current?.abort()
    updateControllerRef.current = undefined
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the row signature
  }, [watchKey])

  useEffect(
    () => () => {
      updateControllerRef.current?.abort()
    },
    [],
  )

  return (
    <ApiKeyEditorView
      t={t}
      credential={credential}
      disabled={disabled}
      editing={editing}
      pending={pending}
      error={error}
      saved={saved}
      nextCredential={nextCredential}
      onToggleEditing={editing ? stopEditing : startEditing}
      onCancelEditing={stopEditing}
      onSubmit={() => {
        void submit()
      }}
      onCredentialChange={(value) => {
        if (value.trim() !== nextCredential.trim()) configureOperation.current = undefined
        setNextCredential(value)
      }}
      onRestore={onRestore}
      actionRef={actionRef}
    />
  )
}
