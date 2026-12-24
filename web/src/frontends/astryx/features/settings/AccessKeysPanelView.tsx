import * as stylex from '@stylexjs/stylex'
import { Banner, Button, Icon, Heading, Text } from '@astryxdesign/core'
import { KeyRound, Plus } from 'lucide-react'

import { useT } from '../../app/i18n'
import { AccessKeyDrawer } from '../access-keys/AccessKeyDrawer'
import { AccessKeyOperationNotices } from './AccessKeyOperationNotices'
import { AccessKeysCollectionContent } from './AccessKeysCollectionContent'
import type { useAccessKeyPanel } from './use-access-key-panel'
import { styles } from './parts/accessKeysPanelStyles'

type AccessKeysPanelModel = ReturnType<typeof useAccessKeyPanel>

interface AccessKeysPanelViewProps {
  state: AccessKeysPanelModel
}

export function AccessKeysPanelView({ state }: AccessKeysPanelViewProps) {
  const t = useT()
  const {
    viewRootRef,
    collectionBusy,
    pageRefreshing,
    groupsQuery,
    channelsQuery,
    data,
    drawerOpen,
    drawerRoute,
    selected,
    groupCatalogState,
    createOperation,
    editOperation,
    rotateOperation,
    deletionAnnouncement,
    setDrawerOpen,
    handleSaved,
    handleRotated,
    handleDeleted,
    checkCreateOperation,
    checkEditOperation,
    checkRotateOperation,
  } = state

  return (
    <div ref={viewRootRef} {...stylex.props(styles.panel)} aria-busy={collectionBusy || undefined}>
      <div {...stylex.props(styles.headerRow)}>
        <div>
          <Heading level={3} xstyle={styles.heading}>
            {t('settings.credentials.accessTitle')}
          </Heading>
          <Text as="p" display="block" xstyle={styles.headingDescription}>
            {t('settings.credentials.accessDescription')}
          </Text>
        </div>
        <Button
          data-access-key-create=""
          size="sm"
          icon={<Icon icon={Plus} size="sm" />}
          label={t('accessKeys.create')}
          onClick={state.createKey}
        />
      </div>
      <span aria-live="polite" {...stylex.props(styles.refreshing)}>
        {pageRefreshing ? t('accessKeys.collection.loading') : ''}
      </span>

      <div {...stylex.props(styles.loginNotice)}>
        <Banner
          status="info"
          icon={<Icon icon={KeyRound} size="xsm" />}
          title={t('accessKeys.loginNotice.title')}
          description={t('accessKeys.loginNotice.description')}
        />
      </div>

      {drawerOpen && (drawerRoute?.mode === 'create' || selected !== null) && (
        <AccessKeyDrawer
          open={drawerOpen}
          record={drawerRoute?.mode === 'create' ? null : selected}
          groups={groupsQuery.data ?? []}
          channels={channelsQuery.data?.items ?? []}
          total={data?.summary.total ?? 0}
          groupCatalogState={groupCatalogState}
          createOperation={createOperation}
          editOperation={
            selected !== null && selected.id === editOperation?.base.id ? editOperation : null
          }
          rotateOperation={
            selected !== null && selected.id === rotateOperation?.base.id ? rotateOperation : null
          }
          onCreateOperation={state.setCreateOperation}
          onEditOperation={state.setEditOperation}
          onRotateOperation={state.setRotateOperation}
          onOpenChange={setDrawerOpen}
          onSaved={handleSaved}
          onRotated={handleRotated}
          onDeleted={handleDeleted}
          renderUnsavedDialog={false}
        />
      )}

      <AccessKeyOperationNotices
        createOperation={createOperation}
        editOperation={editOperation}
        rotateOperation={rotateOperation}
        checkCreateOperation={checkCreateOperation}
        checkEditOperation={checkEditOperation}
        checkRotateOperation={checkRotateOperation}
      />

      <Text as="p" display="block" xstyle={styles.srOnly} aria-live="polite" aria-atomic="true">
        {deletionAnnouncement}
      </Text>

      <AccessKeysCollectionContent state={state} />
    </div>
  )
}
