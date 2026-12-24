import { Badge, Banner, Card, Code, Divider, Heading, Stack, Text } from '@astryxdesign/core'
import type { RefObject } from 'react'

import type { AccessKeyDto, AccessProtocol } from '@shared/control/types'
import type { MessageId } from '@shared/i18n/message-ids'

import type { useT } from '../../../app/i18n'
import { AccessKeyCostLimitEditor } from '../AccessKeyCostLimitEditor'
import type { AccessKeyFormFieldsHandle } from '../AccessKeyFormFields'
import { AccessKeyFormFields } from '../AccessKeyFormFields'
import { AccessKeyOperationFeedback } from '../AccessKeyOperationFeedback'
import { AccessKeyPolicyFields } from '../AccessKeyPolicyFields'
import { AccessKeyScopeEditor } from '../AccessKeyScopeEditor'
import type { useAccessKeyDrawerController } from '../use-access-key-drawer'
import type { drawerDerived } from './drawerDerived'
import type { AccessKeyScopeOption } from '../AccessKeyScopeEditor'
import type {
  AccessKeyScopeDimension,
  AccessKeyScopeMode,
  GroupCatalogState,
} from '@shared/domain/access-keys/access-key-scope'

type DrawerSnapshot = ReturnType<typeof useAccessKeyDrawerController>['snapshot']

export interface DrawerContentProps {
  t: ReturnType<typeof useT>
  snapshot: DrawerSnapshot
  base: AccessKeyDto | null
  derived: ReturnType<typeof drawerDerived>
  mutationFeedbackKey: MessageId | ''
  protocolOptions: ReturnType<
    typeof import('@shared/domain/access-keys/access-key-options').accessKeyProtocolOptions
  >
  groupOptions: AccessKeyScopeOption[]
  modelOptions: AccessKeyScopeOption[]
  modelMismatch: boolean
  groupCatalogState: GroupCatalogState
  modelInput: string
  setScopeMode: (dimension: AccessKeyScopeDimension, mode: AccessKeyScopeMode) => void
  setGroups: (ids: number[]) => void
  setProtocols: (protocols: AccessProtocol[]) => void
  setModels: (models: string[]) => void
  addModel: () => void
  onModelInputChange: (value: string) => void
  formFieldsRef: RefObject<AccessKeyFormFieldsHandle | null>
  onNameChange: (value: string) => void
  onStatusChange: (value: DrawerSnapshot['draft']['status']) => void
  onRpmLimitChange: (value: number) => void
  onConcurrencyLimitChange: (value: number) => void
  onCostLimitChange: (value: DrawerSnapshot['draft']['costLimitRules']) => void
  onExpirationModeChange: (value: DrawerSnapshot['draft']['expirationMode']) => void
  onExpiresAtChange: (value: DrawerSnapshot['draft']['expires_at_ms']) => void
  onSourceModeChange: (value: DrawerSnapshot['draft']['sourceMode']) => void
  onAllowedCidrsChange: (value: DrawerSnapshot['draft']['filters']['allowed_cidrs']) => void
  onSubmit: () => void
}

export function DrawerContent({
  t,
  snapshot,
  base,
  derived,
  mutationFeedbackKey,
  protocolOptions,
  groupOptions,
  modelOptions,
  modelMismatch,
  groupCatalogState,
  modelInput,
  setScopeMode,
  setGroups,
  setProtocols,
  setModels,
  addModel,
  onModelInputChange,
  formFieldsRef,
  onNameChange,
  onStatusChange,
  onRpmLimitChange,
  onConcurrencyLimitChange,
  onCostLimitChange,
  onExpirationModeChange,
  onExpiresAtChange,
  onSourceModeChange,
  onAllowedCidrsChange,
  onSubmit,
}: DrawerContentProps) {
  const { draft } = snapshot
  const { editing, formLocked } = derived
  return (
    <form
      id="access-key-drawer-form"
      onSubmit={(event) => {
        event.preventDefault()
        onSubmit()
      }}
    >
      <Stack gap={5}>
        <Stack as="section" gap={1} aria-labelledby="access-key-impact-summary">
          <Heading level={3} id="access-key-impact-summary">
            {t('accessKeys.drawer.impactSummary')}
          </Heading>
          <Text as="p" type="supporting" color="secondary">
            {t(
              editing
                ? 'accessKeys.drawer.editImpactSummary'
                : 'accessKeys.drawer.createImpactSummary',
            )}
          </Text>
        </Stack>

        <AccessKeyOperationFeedback
          failed={snapshot.failed}
          editNotApplied={snapshot.editNotApplied}
          mutationFeedbackKey={mutationFeedbackKey}
        />

        <Stack as="section" gap={3}>
          <Stack gap={1}>
            <Heading level={3} id="access-key-basic-information">
              {t('accessKeys.drawer.basicInformation')}
            </Heading>
            <Text as="p" type="supporting" color="secondary">
              {t('accessKeys.drawer.basicInformationDescription')}
            </Text>
          </Stack>
          <AccessKeyFormFields
            ref={formFieldsRef}
            name={draft.name}
            status={draft.status}
            rpmLimit={draft.rpm_limit}
            concurrencyLimit={draft.concurrency_limit}
            disabled={formLocked}
            onNameChange={onNameChange}
            onStatusChange={onStatusChange}
            onRpmLimitChange={onRpmLimitChange}
            onConcurrencyLimitChange={onConcurrencyLimitChange}
          />
        </Stack>

        <Divider />

        <Stack as="section" id="access-key-cost-limits" gap={3}>
          <AccessKeyCostLimitEditor
            value={draft.costLimitRules}
            runtimeStatus={base?.cost_limit_status ?? null}
            disabled={formLocked}
            onChange={onCostLimitChange}
          />
        </Stack>

        <Divider />

        <Stack as="section" gap={3}>
          <Stack gap={1}>
            <Heading level={3}>{t('accessKeys.drawer.accessPolicy')}</Heading>
            <Text as="p" type="supporting" color="secondary">
              {t('accessKeys.drawer.accessPolicyDescription')}
            </Text>
          </Stack>
          <AccessKeyPolicyFields
            expirationMode={draft.expirationMode}
            expiresAt={draft.expires_at_ms}
            baseExpiresAt={base?.expires_at_ms}
            sourceMode={draft.sourceMode}
            allowedCidrs={draft.filters.allowed_cidrs}
            disabled={formLocked}
            onExpirationModeChange={onExpirationModeChange}
            onExpiresAtChange={onExpiresAtChange}
            onSourceModeChange={onSourceModeChange}
            onAllowedCidrsChange={onAllowedCidrsChange}
          />
        </Stack>

        <Divider />

        <Stack as="section" id="access-key-scope" gap={3}>
          <Stack gap={1}>
            <Heading level={3}>{t('accessKeys.drawer.permissionScope')}</Heading>
            <Text as="p" type="supporting" color="secondary">
              {t('accessKeys.drawer.permissionScopeDescription')}
            </Text>
          </Stack>
          <Card variant="muted" padding={2}>
            <Stack
              direction="horizontal"
              align="center"
              justify="center"
              wrap="wrap"
              gap={2}
              aria-label={t('accessKeys.drawer.scopeLogic')}
            >
              <Badge label={t('accessKeys.drawer.scopeLogicGroups')} />
              <Code color="secondary">AND</Code>
              <Badge label={t('accessKeys.drawer.scopeLogicProtocols')} />
              <Code color="secondary">AND</Code>
              <Badge label={t('accessKeys.drawer.scopeLogicModels')} />
            </Stack>
          </Card>
          <AccessKeyScopeEditor
            modelInput={modelInput}
            modes={draft.scopeModes}
            filters={draft.filters}
            groupOptions={groupOptions}
            groupCatalogState={groupCatalogState}
            protocolOptions={protocolOptions}
            modelOptions={modelOptions}
            disabled={formLocked}
            modelMismatch={modelMismatch}
            onSetScopeMode={setScopeMode}
            onGroupsChange={setGroups}
            onProtocolsChange={setProtocols}
            onModelsChange={setModels}
            onModelInputChange={onModelInputChange}
            onAddModel={addModel}
          />
          <Banner status="warning" title={t('accessKeys.drawer.scopeExpansionWarning')} />
        </Stack>
      </Stack>
    </form>
  )
}
