import * as stylex from '@stylexjs/stylex'
import { Button, TextInput } from '@astryxdesign/core'
import { useQueryClient } from '@tanstack/react-query'
import { Plus } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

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
  onRestore(item: CredentialItemDto): void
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
    try {
      if (!credential) {
        configureOperation.current ??= createUUID()
        const result = await importGroupCredentials(
          apiClient,
          groupId,
          { credential: value },
          configureOperation.current,
          controller.signal,
        )
        if (updateControllerRef.current !== controller) return
        if (result.group_id !== groupId) throw new InvalidResponseError()
        setNextCredential('')
        setEditing(false)
        configureOperation.current = undefined
        try {
          await applyInvalidationPlan(
            queryClient,
            mutationInvalidationPlans.group.importCredentials(groupId),
          )
        } catch {
          if (!controller.signal.aborted) setError(t('group.credentials.reconcileFailed'))
        }
        return
      }
      const result = await updateCredential(
        apiClient,
        groupId,
        credential.credential_id,
        { credential: value },
        controller.signal,
      )
      if (updateControllerRef.current !== controller) return
      setNextCredential('')
      try {
        await cacheCredentialItem(queryClient, groupId, result)
      } catch {
        setError(t('group.credentials.reconcileFailed'))
        return
      }
      setSaved(true)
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
        setError(t('group.credentials.reconcileFailed'))
      }
    } catch {
      if (controller.signal.aborted || updateControllerRef.current !== controller) return
      setError(
        t(credential ? 'group.credentials.updateFailed' : 'group.credentials.configureFailed'),
      )
    } finally {
      if (updateControllerRef.current === controller) {
        updateControllerRef.current = undefined
        setPending(false)
      }
    }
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
            icon={credential ? undefined : <Plus size={16} aria-hidden="true" />}
            onClick={editing ? stopEditing : startEditing}
          />
        }
      />
      {editing && (
        <form
          id="group-api-key-form"
          {...stylex.props(styles.form)}
          onSubmit={(event) => {
            event.preventDefault()
            void submit()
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
            onChange={(value) => {
              if (value.trim() !== nextCredential.trim()) configureOperation.current = undefined
              setNextCredential(value)
            }}
          />
          <div {...stylex.props(styles.actions)}>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              isDisabled={pending}
              label={t('common.cancel')}
              onClick={stopEditing}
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
          </div>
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
