import { EmptyState, Skeleton, Button, Text } from '@astryxdesign/core'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'

import * as actions from '@shared/control/resources/credentials'

import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import type { MessageId } from '@shared/i18n/message-ids'
import type { CredentialItemDto } from '@shared/control/types'

import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { InlineNotice } from '../../../components/InlineNotice'

import { GroupApiKeyEditor } from './GroupApiKeyEditor'

interface CredentialRunContext {
  client: ReturnType<typeof useQueryClient>
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  t: ReturnType<typeof useT>
  groupId: number
  busyRef: { current: boolean }
  mountedRef: { current: boolean }
  setPending: (pending: string) => void
  setError: (error: string) => void
}

async function runCredentialOperation(
  ctx: CredentialRunContext,
  name: string,
  operation: () => Promise<unknown>,
): Promise<void> {
  const { busyRef, mountedRef, setPending, setError, t } = ctx
  if (busyRef.current) return
  busyRef.current = true
  setPending(name)
  setError('')
  try {
    await operation()
    try {
      await applyInvalidationPlan(
        ctx.client,
        mutationInvalidationPlans.group.importCredentials(ctx.groupId),
      )
    } catch {
      if (mountedRef.current) setError(t('group.credentials.reconcileFailed'))
    }
  } catch {
    const failureKeys: Record<string, MessageId> = {
      restore: 'group.credentials.restoreFailed',
    }
    if (mountedRef.current) setError(t(failureKeys[name] ?? 'group.credentials.reconcileFailed'))
  } finally {
    busyRef.current = false
    if (mountedRef.current) setPending('')
  }
}

export function GroupCredentialsTab({ groupId }: { groupId: number }) {
  return <CredentialDetail key={groupId} groupId={groupId} />
}

function CredentialDetail({ groupId }: { groupId: number }) {
  const t = useT()
  const { apiClient } = useAppServices()
  const client = useQueryClient()

  const query = useQuery(actions.credentialQueryOptions(apiClient, groupId))
  const [pending, setPending] = useState('')
  const [error, setError] = useState('')

  const busyRef = useRef(false)
  const mountedRef = useRef(true)
  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const item = query.data?.credential
  const restore = (restored: CredentialItemDto) =>
    void runCredentialOperation(
      {
        client,
        apiClient,
        t,
        groupId,
        busyRef,
        mountedRef,
        setPending,
        setError,
      },
      'restore',
      () => actions.restoreCredential(apiClient, groupId, restored.credential_id),
    )

  if (query.isPending || query.isError) {
    return (
      <section aria-labelledby="group-credentials-heading">
        <Text as="h2" type="body" weight="semibold" display="block" id="group-credentials-heading">
          {t('group.credentials.apiKeysTitle')}
        </Text>

        {query.isPending ? (
          <Skeleton />
        ) : (
          <EmptyState
            title={t('group.credentials.loadFailed')}
            actions={<Button label={t('common.retry')} onClick={() => void query.refetch()} />}
          />
        )}
      </section>
    )
  }

  return (
    <>
      <GroupApiKeyEditor
        groupId={groupId}
        credential={item ?? null}
        disabled={!!pending}
        onRestore={restore}
      />
      {error && <InlineNotice tone="danger">{error}</InlineNotice>}
    </>
  )
}
