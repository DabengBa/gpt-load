import { Button, EmptyState, Skeleton, Icon, Text } from '@astryxdesign/core'
import { Dialog, DialogHeader } from '@astryxdesign/core/Dialog'
import * as stylex from '@stylexjs/stylex'
import { RefreshCw, Settings, TriangleAlert } from 'lucide-react'
import type { ComponentProps, ReactNode } from 'react'
import { useT } from '../../../app/i18n'
import { InlineNotice } from '../../../components/InlineNotice'
import { SectionHeader } from '../../../components/SectionHeader'
import { GroupSettingsBaseForm } from './GroupSettingsBaseForm'
import { GroupSettingsSiteAccessSection } from './GroupSettingsSiteAccessSection'
import { GroupSettingsSaveBar } from './GroupSettingsSaveBar'

export function GroupSettingsView({
  unified,
  recovery,
  recoverCombined,
  refreshing,
  loading,
  failed,
  retry,
  editor,
  unsavedChangesDialog,
}: {
  unified: boolean
  recovery: 'checking' | 'failed' | 'review' | null
  recoverCombined: () => Promise<void>
  refreshing: boolean
  loading: boolean
  failed: boolean
  retry: () => void
  editor: ComponentProps<typeof GroupSettingsEditor> | null
  unsavedChangesDialog: ReactNode
}) {
  const t = useT()
  return (
    <section
      {...stylex.props(styles.root)}
      aria-labelledby={unified ? undefined : 'group-settings-heading'}
      aria-label={unified ? t('group.settings.title') : undefined}
    >
      {!unified && (
        <SectionHeader headingId="group-settings-heading" title={t('group.settings.title')} />
      )}

      {recovery === 'failed' && (
        <Text as="div" type="inherit" display="block" role="alert">
          {t('group.settings.recoveryFailed')}
          <Button size="sm" label={t('common.retry')} onClick={() => void recoverCombined()} />
        </Text>
      )}
      {recovery === 'review' && <Text as="div" type="inherit" display="block" role="alert">{t('group.settings.recoveryReview')}</Text>}

      {refreshing && (
        <Text as="div" type="inherit" display="block"
          role="status"
          aria-label={t('group.settings.loading')}
          xstyle={styles.refreshing}
        >
          <Icon icon={RefreshCw} size="xsm" />
        </Text>
      )}

      {loading ? (
        <Text as="div" type="inherit" display="block"
          role="status"
          aria-label={t('group.settings.loading')}
          xstyle={styles.skeleton}
        >
          <Skeleton height={42} radius={2} />
          <Skeleton height={42} radius={2} />
          <Skeleton height={42} radius={2} />
          <Skeleton height={120} radius={2} />
        </Text>
      ) : failed ? (
        <Text as="div" type="inherit" display="block" role="alert">
          <EmptyState
            title={t('group.settings.loadFailed')}
            icon={<Icon icon={TriangleAlert} size="md" />}
            actions={
              <Button variant="secondary" size="sm" label={t('common.retry')} onClick={retry} />
            }
          />
        </Text>
      ) : editor ? (
        <GroupSettingsEditor {...editor} />
      ) : null}
      {unsavedChangesDialog}
    </section>
  )
}

function GroupSettingsEditor({
  unified,
  error,
  siteAccessInvalid,
  connectionSiteAccessMissing,
  rootConfirmationRequired,
  channelParamsDisabled,
  connectionPanelOpen,
  onConnectionPanelChange,
  form,
  siteAccess,
  enabledPending,
  headerActionsTarget,

  advanced,
  saveBar,
}: {
  unified: boolean
  error: string
  siteAccessInvalid: boolean
  connectionSiteAccessMissing: string | undefined
  rootConfirmationRequired: boolean
  channelParamsDisabled: boolean
  connectionPanelOpen: boolean
  onConnectionPanelChange: (open: boolean) => void
  form: Omit<ComponentProps<typeof GroupSettingsBaseForm>, 'section' | 'siteAccessFields'>
  siteAccess: ComponentProps<typeof GroupSettingsSiteAccessSection>
  enabledPending: boolean
  headerActionsTarget: HTMLElement | null

  advanced: ReactNode
  saveBar: ComponentProps<typeof GroupSettingsSaveBar>
}) {
  const t = useT()
  return (
    <>
      {error !== '' && <InlineNotice tone="danger">{error}</InlineNotice>}
      {siteAccessInvalid && !connectionPanelOpen && connectionSiteAccessMissing && (
        <InlineNotice tone="danger">{connectionSiteAccessMissing}</InlineNotice>
      )}
      {rootConfirmationRequired && (
        <InlineNotice tone="danger">{t('siteAccess.confirmError')}</InlineNotice>
      )}
      {channelParamsDisabled && (
        <InlineNotice
          tone="danger"
          action={
            <Button
              variant="secondary"
              size="sm"
              label={t('common.retry')}
              onClick={form.onChannelsRetry}
            />
          }
        >
          {t('group.settings.base.channelCatalogUnavailable')}
        </InlineNotice>
      )}
      <Text as="div" type="inherit" display="block" xstyle={styles.layout}>
        <Text as="div" type="inherit" display="block" xstyle={styles.content}>
          {unified ? (
            <GroupSettingsSiteAccessSection
              {...siteAccess}
              providerPlaceholder={
                form.channelId === 'siliconflow'
                  ? 'https://cloud.siliconflow.cn'
                  : 'https://example.com'
              }
              renderCard={(header, provider, details) => (
                <GroupSettingsBaseForm
                  section="general"
                  unified
                  hideConnectionFields
                  {...form}
                  groupConnectionSettings={
                    <Button
                      size="sm"
                      variant="secondary"
                      icon={<Icon icon={Settings} size="sm" />}
                      label={t('group.settings.baseURLHint.connectionSettings')}
                      isDisabled={form.pending}
                      onClick={() => onConnectionPanelChange(true)}
                    />
                  }
                  enabledPending={enabledPending}
                  headerActionsTarget={headerActionsTarget}
                  siteAccessHeader={header}
                  providerField={provider}
                  siteAccessFields={details}
                />
              )}
            />
          ) : (
            <GroupSettingsBaseForm
              section="general"
              {...form}
              enabledPending={enabledPending}
              siteAccessFields={<GroupSettingsSiteAccessSection {...siteAccess} />}
            />
          )}

          {advanced}
        </Text>
      </Text>
      {unified && connectionPanelOpen && (
        <Dialog
          isOpen={connectionPanelOpen}
          onOpenChange={(open) => {
            if (!open) onConnectionPanelChange(false)
          }}
          width={560}
          aria-label={t('group.settings.baseURLHint.connectionSettings')}
        >
          <DialogHeader
            title={t('group.settings.baseURLHint.connectionSettings')}
            onOpenChange={(open) => {
              if (!open) onConnectionPanelChange(false)
            }}
          />
          <Text as="div" type="inherit" display="block" xstyle={styles.connectionPanel}>
            {siteAccessInvalid && connectionSiteAccessMissing && (
              <InlineNotice tone="danger">{connectionSiteAccessMissing}</InlineNotice>
            )}
            <GroupSettingsBaseForm
              section="general"
              showTitle={false}
              showDescription={false}
              unified={false}
              {...form}
              connectionPanelOpen
              siteAccessFields={
                <GroupSettingsSiteAccessSection
                  {...siteAccess}
                  showProvider={false}
                  showStatus={false}
                />
              }
            />
          </Text>
        </Dialog>
      )}
      {!unified && <GroupSettingsSaveBar {...saveBar} />}
    </>
  )
}

const styles = stylex.create({
  root: {
    display: 'grid',
    gap: 0,
    minWidth: 0,
    paddingTop: 0,
  },
  refreshing: {
    display: 'flex',
    justifyContent: 'flex-end',
    color: 'var(--color-text-faint)',
    paddingBottom: 'var(--space-2)',
  },
  skeleton: {
    display: 'grid',
    gap: 'var(--space-3)',
  },
  layout: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    alignItems: 'start',
    marginTop: 0,
  },
  content: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-4)',
  },
  connectionPanel: {
    display: 'grid',
    minWidth: 0,
    gap: 'var(--space-4)',
    padding: 'var(--space-4)',
  },
})
