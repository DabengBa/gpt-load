import {
  Code,
  Collapsible,
  Divider,
  Heading,
  Stack,
  StackItem,
  Switch,
  Text,
  TextInput,
} from '@astryxdesign/core'
import type { ReactNode } from 'react'

import type {
  AccessProtocol,
  GroupModelItemDto,
  GroupSettingsDto,
  HeaderRulesDto,
  ParameterOverrideRuleDto,
  ProxyConfiguredMode,
} from '@shared/control/types'

import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../../../app/i18n'
import { HeaderRulesEditor } from '../../../components/HeaderRulesEditor'
import { ProxyOverrideControl } from '../../../components/ProxyOverrideControl'
import { SettingBlock, SettingRow } from '../../../components/setting-chrome'
import { ParameterOverrideRulesEditor } from './ParameterOverrideRulesEditor'
import {
  groupTimeoutKeys,
  type GroupPolicyCountKey,
  type GroupSettingsDraft,
  type GroupTimeoutKey,
} from '@shared/domain/groups/settings/group-settings-patch'
import { monoInputStyle } from '../../../components/mono-input-style'

const policyRows = [
  {
    key: 'blacklist_threshold',
    helpKey: 'blacklistThresholdHelp',
  },
] as const

export interface GroupSettingsAdvancedProps {
  standalone?: boolean
  footer?: ReactNode
  saved: GroupSettingsDto
  draft: GroupSettingsDraft
  pending: boolean
  proxy: {
    mode: ProxyConfiguredMode
    endpoint: string
    supported: boolean
    overridden: boolean
    pendingRestore: boolean
    value: string
    disabled: boolean
  }
  onProxyModeChange: (mode: ProxyConfiguredMode) => void
  onProxyEndpointChange: (value: string) => void
  onToggleProxy: () => void
  websocket: {
    overridden: boolean
    pendingRestore: boolean
    label: string
  }
  onToggleWebsocket: () => void
  onSetWebsocket: (value: boolean) => void
  reasoningStatusFilter: {
    overridden: boolean
    label: string
  }
  onToggleReasoningStatusFilter: () => void
  onSetReasoningStatusFilter: (value: boolean) => void
  affinity: {
    overridden: boolean
    pendingRestore: boolean
    label: string
  }
  onToggleAffinity: () => void
  onSetAffinity: (value: boolean) => void
  isPendingRestore: (key: GroupTimeoutKey | GroupPolicyCountKey) => boolean
  onSetTimeoutOverride: (key: GroupTimeoutKey, enabled: boolean) => void
  onSetTimeoutValue: (key: GroupTimeoutKey, value: string) => void
  onSetPolicyCountOverride: (key: GroupPolicyCountKey, enabled: boolean) => void
  onSetPolicyCountValue: (key: GroupPolicyCountKey, value: string) => void
  onPolicyCountError: (key: GroupPolicyCountKey) => string | undefined
  parameterOverrides: {
    revision: number
    protocols: AccessProtocol[]
    models: GroupModelItemDto[]
    onValidChange: (value: boolean) => void
    onInvalidEditsChange: (value: boolean) => void
    onChange: (value: ParameterOverrideRuleDto[]) => void
  }
  headerRules: {
    overridden: boolean
    pendingRestore: boolean
    revision: number
    value: HeaderRulesDto
    summary: string
    onToggle: () => void
    onValidChange: (value: boolean) => void
    onInvalidEditsChange: (value: boolean) => void
    onChange: (value: HeaderRulesDto) => void
  }
}

type AdvancedProps = GroupSettingsAdvancedProps
type AdvancedTranslate = ReturnType<typeof useT>

type RuntimeProps = AdvancedProps & { t: AdvancedTranslate }

function WebsocketRow({
  t,
  draft,
  pending,
  websocket,
  onToggleWebsocket,
  onSetWebsocket,
}: RuntimeProps) {
  return (
    <SettingRow
      label={t('group.settings.runtime.responses_websocket_enabled')}
      value={websocket.pendingRestore ? t('group.settings.runtime.resetPending') : websocket.label}
      help={t('group.settings.runtime.websocketHelp')}
      sourceLabel={
        websocket.overridden
          ? t('group.settings.runtime.override')
          : websocket.pendingRestore
            ? t('group.settings.runtime.pendingRestoreSource')
            : t('group.settings.runtime.inherited')
      }
      actionLabel={
        websocket.overridden
          ? t('group.settings.runtime.useInherited')
          : t('group.settings.runtime.useOverride')
      }
      overridden={websocket.overridden}
      pendingRestore={websocket.pendingRestore}
      disabled={pending}
      onToggle={onToggleWebsocket}
      control={
        <Switch
          size="sm"
          value={draft.overrides.responses_websocket_enabled ?? false}
          isDisabled={pending}
          label={t('group.settings.runtime.responses_websocket_enabled')}
          isLabelHidden
          onChange={onSetWebsocket}
        />
      }
    />
  )
}

function ReasoningRow({
  t,
  draft,
  pending,
  reasoningStatusFilter,
  onToggleReasoningStatusFilter,
  onSetReasoningStatusFilter,
}: RuntimeProps) {
  return (
    <SettingRow
      label={t('group.settings.runtime.responses_reasoning_status_filter_enabled')}
      value={reasoningStatusFilter.label}
      help={t('group.settings.runtime.reasoningStatusFilterHelp')}
      sourceLabel={
        reasoningStatusFilter.overridden
          ? t('group.settings.runtime.override')
          : t('group.settings.runtime.groupDefault')
      }
      actionLabel={
        reasoningStatusFilter.overridden
          ? t('group.settings.runtime.useDefault')
          : t('group.settings.runtime.useOverride')
      }
      overridden={reasoningStatusFilter.overridden}
      disabled={pending}
      onToggle={onToggleReasoningStatusFilter}
      control={
        <Switch
          size="sm"
          value={draft.overrides.responses_reasoning_status_filter_enabled ?? false}
          isDisabled={pending}
          label={t('group.settings.runtime.responses_reasoning_status_filter_enabled')}
          isLabelHidden
          onChange={onSetReasoningStatusFilter}
        />
      }
    />
  )
}

function ProxyRow({
  t,
  saved,
  pending,
  proxy,
  onToggleProxy,
  onProxyModeChange,
  onProxyEndpointChange,
}: RuntimeProps) {
  return (
    <SettingRow
      label={t('common.proxy.title')}
      value={proxy.value}
      help={proxy.supported ? undefined : t('common.proxy.unsupportedHelp')}
      sourceLabel={
        !proxy.supported
          ? t('common.proxy.unsupportedBadge')
          : proxy.overridden
            ? t('group.settings.runtime.override')
            : proxy.pendingRestore
              ? t('group.settings.runtime.pendingRestoreSource')
              : t('group.settings.runtime.inherited')
      }
      actionLabel={
        proxy.overridden
          ? t('group.settings.runtime.useInherited')
          : t('group.settings.runtime.useOverride')
      }
      overridden={proxy.supported && proxy.overridden}
      pendingRestore={proxy.supported && proxy.pendingRestore}
      locked={!proxy.supported}
      disabled={proxy.disabled}
      onToggle={onToggleProxy}
      control={
        <ProxyOverrideControl
          base={saved.proxy}
          mode={proxy.mode}
          endpoint={proxy.endpoint}
          disabled={pending}
          onModeChange={onProxyModeChange}
          onEndpointChange={onProxyEndpointChange}
        />
      }
    />
  )
}

function TimeoutRows({
  t,
  draft,
  saved,
  pending,
  isPendingRestore,
  onSetTimeoutOverride,
  onSetTimeoutValue,
}: RuntimeProps) {
  return (
    <>
      {groupTimeoutKeys.map((key) => (
        <SettingRow
          key={key}
          label={t(`group.settings.runtime.${key}` as MessageId)}
          value={
            isPendingRestore(key)
              ? t('group.settings.runtime.resetPending')
              : t('group.settings.runtime.effective', {
                  value: saved.effective[key],
                })
          }
          sourceLabel={
            draft.overrides[key] !== undefined
              ? t('group.settings.runtime.override')
              : isPendingRestore(key)
                ? t('group.settings.runtime.pendingRestoreSource')
                : t('group.settings.runtime.inherited')
          }
          actionLabel={
            draft.overrides[key] === undefined
              ? t('group.settings.runtime.useOverride')
              : t('group.settings.runtime.useInherited')
          }
          overridden={draft.overrides[key] !== undefined}
          pendingRestore={isPendingRestore(key)}
          disabled={pending}
          onToggle={() => onSetTimeoutOverride(key, draft.overrides[key] === undefined)}
          control={
            <Stack direction="horizontal" align="center" gap={2}>
              <StackItem size="fill">
                <TextInput
                  type="text"
                  size="sm"
                  controlStyle={monoInputStyle}
                  value={String(draft.overrides[key])}
                  label={t('group.settings.runtime.valueFor', {
                    field: t(`group.settings.runtime.${key}` as MessageId),
                  })}
                  isLabelHidden
                  isDisabled={pending}
                  status={
                    key === 'stream_total_timeout' &&
                    draft.overrides[key] !== undefined &&
                    (!Number.isSafeInteger(draft.overrides[key]) ||
                      draft.overrides[key] < 0 ||
                      draft.overrides[key] > 9_223_372_036)
                      ? {
                          type: 'error',
                          message: t('group.settings.runtime.streamTotalTimeoutError'),
                        }
                      : undefined
                  }
                  onChange={(value) => onSetTimeoutValue(key, value)}
                />
              </StackItem>
              <Code color="secondary" aria-hidden="true">
                {t('group.settings.runtime.seconds')}
              </Code>
            </Stack>
          }
        />
      ))}
    </>
  )
}

function PolicyRows({
  t,
  draft,
  saved,
  pending,
  isPendingRestore,
  onSetPolicyCountOverride,
  onSetPolicyCountValue,
  onPolicyCountError,
}: RuntimeProps) {
  return (
    <>
      {policyRows.map((policy) => (
        <SettingRow
          key={policy.key}
          label={t(`group.settings.runtime.${policy.key}` as MessageId)}
          value={
            isPendingRestore(policy.key)
              ? t('group.settings.runtime.resetPending')
              : t('group.settings.runtime.effectiveCount', {
                  value: saved.effective[policy.key],
                })
          }
          help={t(`group.settings.runtime.${policy.helpKey}` as MessageId)}
          sourceLabel={
            draft.overrides[policy.key] !== undefined
              ? t('group.settings.runtime.override')
              : isPendingRestore(policy.key)
                ? t('group.settings.runtime.pendingRestoreSource')
                : t('group.settings.runtime.inherited')
          }
          actionLabel={
            draft.overrides[policy.key] === undefined
              ? t('group.settings.runtime.useOverride')
              : t('group.settings.runtime.useInherited')
          }
          overridden={draft.overrides[policy.key] !== undefined}
          pendingRestore={isPendingRestore(policy.key)}
          disabled={pending}
          onToggle={() =>
            onSetPolicyCountOverride(policy.key, draft.overrides[policy.key] === undefined)
          }
          control={
            <Stack direction="horizontal" align="center" gap={2}>
              <StackItem size="fill">
                <TextInput
                  id={`group-settings-${policy.key}`}
                  type="text"
                  size="sm"
                  controlStyle={monoInputStyle}
                  value={String(draft.overrides[policy.key])}
                  label={t('group.settings.runtime.valueFor', {
                    field: t(`group.settings.runtime.${policy.key}` as MessageId),
                  })}
                  isLabelHidden
                  isDisabled={pending}
                  status={
                    onPolicyCountError(policy.key) === undefined
                      ? undefined
                      : {
                          type: 'error',
                          message: onPolicyCountError(policy.key) ?? '',
                        }
                  }
                  statusVariant="tooltip"
                  onChange={(value) => onSetPolicyCountValue(policy.key, value)}
                />
              </StackItem>
              <Code color="secondary" aria-hidden="true">
                {t('group.settings.runtime.countUnit')}
              </Code>
            </Stack>
          }
        />
      ))}
    </>
  )
}

function AffinityRow({
  t,
  draft,
  pending,
  affinity,
  onToggleAffinity,
  onSetAffinity,
}: RuntimeProps) {
  return (
    <SettingRow
      label={t('group.settings.runtime.affinity_enabled')}
      value={affinity.pendingRestore ? t('group.settings.runtime.resetPending') : affinity.label}
      help={t('group.settings.runtime.affinityHelp')}
      sourceLabel={
        affinity.overridden
          ? t('group.settings.runtime.override')
          : affinity.pendingRestore
            ? t('group.settings.runtime.pendingRestoreSource')
            : t('group.settings.runtime.inherited')
      }
      actionLabel={
        affinity.overridden
          ? t('group.settings.runtime.useInherited')
          : t('group.settings.runtime.useOverride')
      }
      overridden={affinity.overridden}
      pendingRestore={affinity.pendingRestore}
      divided={false}
      disabled={pending}
      onToggle={onToggleAffinity}
      control={
        <Switch
          size="sm"
          value={draft.overrides.affinity_enabled ?? false}
          isDisabled={pending}
          label={t('group.settings.runtime.affinity_enabled')}
          isLabelHidden
          onChange={onSetAffinity}
        />
      }
    />
  )
}

function RuntimeSettingsSection(props: RuntimeProps) {
  return (
    <Stack as="section" id="settings-runtime" gap={3}>
      <Divider />
      <Heading level={3}>{props.t('group.settings.sections.runtime')}</Heading>
      <Stack gap={1}>
        <WebsocketRow {...props} />
        <ReasoningRow {...props} />
        <ProxyRow {...props} />
        <TimeoutRows {...props} />
        <PolicyRows {...props} />
        <AffinityRow {...props} />
      </Stack>
    </Stack>
  )
}

function ParameterSettingsSection({
  t,
  pending,
  draft,
  parameterOverrides,
}: Pick<AdvancedProps, 'pending' | 'draft' | 'parameterOverrides'> & { t: AdvancedTranslate }) {
  return (
    <Stack as="section" id="settings-parameters" gap={3}>
      <Divider />
      <Stack as="header" gap={1}>
        <Heading level={3}>{t('group.settings.sections.parameters')}</Heading>
        <Text as="p" type="supporting" color="secondary">
          {t('group.settings.parameterOverrides.description')}
        </Text>
      </Stack>
      <ParameterOverrideRulesEditor
        key={parameterOverrides.revision}
        value={draft.overrides.parameter_overrides ?? []}
        protocols={parameterOverrides.protocols}
        models={parameterOverrides.models}
        disabled={pending}
        onValidChange={parameterOverrides.onValidChange}
        onInvalidEditsChange={parameterOverrides.onInvalidEditsChange}
        onChange={parameterOverrides.onChange}
      />
    </Stack>
  )
}

function HeaderSettingsSection({
  t,
  pending,
  headerRules,
}: Pick<AdvancedProps, 'pending' | 'headerRules'> & { t: AdvancedTranslate }) {
  return (
    <Stack as="section" id="settings-headers" gap={3}>
      <Divider />
      <SettingBlock
        title={t('group.settings.sections.headers')}
        help={t('group.settings.headers.description')}
        meta={headerRules.summary}
        sourceLabel={
          headerRules.overridden
            ? t('group.settings.runtime.override')
            : headerRules.pendingRestore
              ? t('group.settings.runtime.pendingRestoreSource')
              : t('group.settings.runtime.inherited')
        }
        actionLabel={
          headerRules.overridden
            ? t('group.settings.runtime.useInherited')
            : t('group.settings.runtime.useOverride')
        }
        overridden={headerRules.overridden}
        pendingRestore={headerRules.pendingRestore}
        disabled={pending}
        onToggle={() => headerRules.onToggle()}
      >
        <HeaderRulesEditor
          key={headerRules.revision}
          value={headerRules.value}
          disabled={pending || !headerRules.overridden}
          showAdd={headerRules.overridden}
          removeLabel={t('group.settings.runtime.headerRemove')}
          removeHint={t('group.settings.runtime.headerRemoveHint')}
          onValidChange={(value) => headerRules.onValidChange(value)}
          onInvalidEditsChange={(value) => headerRules.onInvalidEditsChange(value)}
          onChange={headerRules.onChange}
        />
      </SettingBlock>
    </Stack>
  )
}

function AdvancedSections(props: AdvancedProps & { t: AdvancedTranslate }) {
  return (
    <Stack gap={4}>
      <RuntimeSettingsSection {...props} />
      <ParameterSettingsSection
        t={props.t}
        pending={props.pending}
        draft={props.draft}
        parameterOverrides={props.parameterOverrides}
      />
      <HeaderSettingsSection t={props.t} pending={props.pending} headerRules={props.headerRules} />
    </Stack>
  )
}

export function GroupSettingsAdvanced(props: GroupSettingsAdvancedProps) {
  const t = useT()
  const { standalone = false, footer } = props
  return (
    <Stack gap={3}>
      {!standalone && <Divider />}
      <Collapsible
        defaultIsOpen={false}
        trigger={
          <Text as="span" type="body" weight="semibold" color="secondary">
            {t('group.settings.advanced')}
          </Text>
        }
        data-testid="group-settings-advanced"
      >
        <Stack gap={3} paddingBlock={3}>
          <AdvancedSections {...props} t={t} />
          {footer && (
            <Stack as="footer" gap={3}>
              <Divider />
              {footer}
            </Stack>
          )}
        </Stack>
      </Collapsible>
    </Stack>
  )
}
