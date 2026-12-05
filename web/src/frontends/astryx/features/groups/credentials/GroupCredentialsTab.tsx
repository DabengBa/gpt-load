import { EmptyState, Skeleton, Button } from '@astryxdesign/core'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from '@tanstack/react-router'
import { Plus } from 'lucide-react'
import * as stylex from '@stylexjs/stylex'
import * as actions from '@shared/control/resources/credentials'

import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import type { MessageId } from '@shared/i18n/message-ids'
import type { CredentialItemDto } from '@shared/control/types'
import { pagePath } from '@shared/routing/page-routes'
import { useT } from '../../../app/i18n'
import { useAppServices } from '../../../app/services'
import { InlineNotice } from '../../../components/InlineNotice'
import { GroupCredentialRecord } from './GroupCredentialRecord'
import { GroupApiKeyEditor } from './GroupApiKeyEditor'

const styles = stylex.create({
  cardHeader: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: 'var(--space-2)',
    paddingBlock: 'var(--space-2)',
  },
  heading: {
    margin: 0,
    fontSize: 'var(--text-body)',
    fontWeight: 650,
  },
  content: {
    paddingBottom: 'var(--space-2)',
  },
  empty: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: 'var(--space-1)',
    paddingTop: 'var(--space-3)',
    paddingBottom: 'var(--space-3)',
  },
  emptyCopy: { minWidth: 0 },
  emptyTitle: { margin: 0, fontSize: 'var(--text-body)', fontWeight: 650 },
  emptyDescription: { margin: 0, color: 'var(--color-text-muted)', fontSize: 'var(--text-sm)' },
})

export function GroupCredentialsTab({ groupId }: { groupId: number }) {
  return <CredentialDetail key={groupId} groupId={groupId} />
}

function CredentialDetail({ groupId }: { groupId: number }) {
  const t = useT()
  const { apiClient } = useAppServices()
  const client = useQueryClient()
  const navigate = useNavigate()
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

  async function reconcile() {
    await applyInvalidationPlan(client, mutationInvalidationPlans.group.importCredentials(groupId))
  }
  async function run(name: string, operation: () => Promise<unknown>) {
    if (busyRef.current) return
    busyRef.current = true
    setPending(name)
    setError('')
    try {
      await operation()
      try {
        await reconcile()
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
  function configure() {
    void navigate({
      to: pagePath('import'),
      search: { mode: 'existing', group_id: String(groupId) },
    })
  }

  const item = query.data?.credential
  const restore = (restored: CredentialItemDto) =>
    void run('restore', () =>
      actions.restoreCredential(apiClient, groupId, restored.credential_id),
    )

  return (
    <section aria-labelledby="group-credentials-heading">
      <header {...stylex.props(styles.cardHeader)}>
        <h2 id="group-credentials-heading" {...stylex.props(styles.heading)}>
          {t('group.credentials.apiKeysTitle')}
        </h2>
        <Button
          size="sm"
          label={t('group.credentials.add')}
          icon={<Plus size={16} />}
          onClick={configure}
        />
      </header>
      <div {...stylex.props(styles.content)}>
        {query.isPending ? (
          <Skeleton />
        ) : query.isError ? (
          <EmptyState
            title={t('group.credentials.loadFailed')}
            actions={<Button label={t('common.retry')} onClick={() => void query.refetch()} />}
          />
        ) : !item ? (
          <section {...stylex.props(styles.empty)}>
            <div {...stylex.props(styles.emptyCopy)}>
              <h3 {...stylex.props(styles.emptyTitle)}>{t('group.credentials.emptyTitle')}</h3>
              <p {...stylex.props(styles.emptyDescription)}>
                {t('group.credentials.emptyDescription')}
              </p>
            </div>
          </section>
        ) : (
          <>
            {error && <InlineNotice tone="danger">{error}</InlineNotice>}
            <GroupCredentialRecord item={item} busy={!!pending} onRestore={restore} />
            <GroupApiKeyEditor
              groupId={groupId}
              credential={item}
              disabled={!!pending}
            />
          </>
        )}
      </div>
    </section>
  )
}
