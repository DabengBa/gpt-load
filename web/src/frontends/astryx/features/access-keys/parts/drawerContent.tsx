import { Text } from '@astryxdesign/core'
import { Heading } from '@astryxdesign/core/Heading'
import * as stylex from '@stylexjs/stylex'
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
import { styles } from './accessKeyDrawerStyles'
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
      {...stylex.props(styles.form)}
      onSubmit={(event) => {
        event.preventDefault()
        onSubmit()
      }}
    >
      <section aria-labelledby="access-key-impact-summary">
        <Heading level={3} id="access-key-impact-summary" xstyle={styles.sectionTitle}>
          {t('accessKeys.drawer.impactSummary')}
        </Heading>
        <Text as="p" display="block" xstyle={styles.sectionDescription}>
          {t(
            editing
              ? 'accessKeys.drawer.editImpactSummary'
              : 'accessKeys.drawer.createImpactSummary',
          )}
        </Text>
      </section>
      <AccessKeyOperationFeedback
        failed={snapshot.failed}
        editNotApplied={snapshot.editNotApplied}
        mutationFeedbackKey={mutationFeedbackKey}
      />

      <section>
        <Heading level={3} id="access-key-basic-information" xstyle={styles.sectionTitle}>
          {t('accessKeys.drawer.basicInformation')}
        </Heading>
        <Text as="p" display="block" xstyle={styles.sectionDescription}>
          {t('accessKeys.drawer.basicInformationDescription')}
        </Text>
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
      </section>

      <section id="access-key-cost-limits" {...stylex.props(styles.section)}>
        <AccessKeyCostLimitEditor
          value={draft.costLimitRules}
          runtimeStatus={base?.cost_limit_status ?? null}
          disabled={formLocked}
          onChange={onCostLimitChange}
        />
      </section>

      <section {...stylex.props(styles.section)}>
        <Heading level={3} xstyle={styles.sectionTitle}>
          {t('accessKeys.drawer.accessPolicy')}
        </Heading>
        <Text as="p" display="block" xstyle={styles.sectionDescription}>
          {t('accessKeys.drawer.accessPolicyDescription')}
        </Text>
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
      </section>

      <section id="access-key-scope" {...stylex.props(styles.section)}>
        <Heading level={3} xstyle={styles.sectionTitle}>
          {t('accessKeys.drawer.permissionScope')}
        </Heading>
        <Text as="p" display="block" xstyle={styles.sectionDescription}>
          {t('accessKeys.drawer.permissionScopeDescription')}
        </Text>
        <Text as="div" type="inherit" display="block" xstyle={styles.scopeLogic} aria-label={t('accessKeys.drawer.scopeLogic')}>
          <Text as="span" type="inherit" xstyle={styles.scopeLogicTerm}>
            {t('accessKeys.drawer.scopeLogicGroups')}
          </Text>
          <b {...stylex.props(styles.scopeLogicJoin)}>AND</b>
          <Text as="span" type="inherit" xstyle={styles.scopeLogicTerm}>
            {t('accessKeys.drawer.scopeLogicProtocols')}
          </Text>
          <b {...stylex.props(styles.scopeLogicJoin)}>AND</b>
          <Text as="span" type="inherit" xstyle={styles.scopeLogicTerm}>
            {t('accessKeys.drawer.scopeLogicModels')}
          </Text>
        </Text>
        <Text as="div" type="inherit" display="block" xstyle={styles.scopeEditors}>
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
        </Text>
        <Text as="div" type="inherit" display="block" xstyle={styles.scopeWarning}>
          <Text as="span" type="inherit" xstyle={styles.scopeWarningGlyph} aria-hidden="true">
            !
          </Text>
          <Text as="p" display="block" type="inherit" xstyle={styles.scopeWarningText}>
            {t('accessKeys.drawer.scopeExpansionWarning')}
          </Text>
        </Text>
      </section>
    </form>
  )
}
