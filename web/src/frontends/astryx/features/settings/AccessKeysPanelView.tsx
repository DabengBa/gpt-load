import {
  Banner,
  Button,
  Heading,
  Icon,
  Stack,
  Text,
  Toolbar,
  VisuallyHidden,
} from '@astryxdesign/core'
import { KeyRound, Plus } from 'lucide-react'

import { useT } from '../../app/i18n'
import { AccessKeyDrawer } from '../access-keys/AccessKeyDrawer'
import { AccessKeyOperationNotices } from './AccessKeyOperationNotices'
import { AccessKeysCollectionContent } from './AccessKeysCollectionContent'
import type { useAccessKeyPanel } from './use-access-key-panel'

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
    <Stack ref={viewRootRef} gap={3} aria-busy={collectionBusy || undefined}>
      <Toolbar
        label={t('settings.credentials.accessTitle')}
        startContent={
          <Stack gap={1}>
            <Heading level={3}>{t('settings.credentials.accessTitle')}</Heading>
            <Text as="p" type="supporting" color="secondary">
              {t('settings.credentials.accessDescription')}
            </Text>
          </Stack>
        }
        endContent={
          <Button
            data-access-key-create=""
            size="sm"
            icon={<Icon icon={Plus} size="sm" />}
            label={t('accessKeys.create')}
            onClick={state.createKey}
          />
        }
      />

      {pageRefreshing && (
        <Text as="span" type="supporting" color="secondary" aria-live="polite">
          {t('accessKeys.collection.loading')}
        </Text>
      )}

      <Banner
        status="info"
        icon={<Icon icon={KeyRound} size="xsm" />}
        title={t('accessKeys.loginNotice.title')}
        description={t('accessKeys.loginNotice.description')}
      />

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

      <VisuallyHidden aria-live="polite" aria-atomic="true">
        {deletionAnnouncement}
      </VisuallyHidden>

      <AccessKeysCollectionContent state={state} />
    </Stack>
  )
}
