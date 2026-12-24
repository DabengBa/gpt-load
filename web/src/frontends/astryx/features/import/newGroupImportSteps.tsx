import type { ModelTouch } from '../models/use-model-alias-editor'
import * as stylex from '@stylexjs/stylex'
import { ArrowRight, Plus, RefreshCw } from 'lucide-react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'
import {
  type ModelAliasEditorLabels,
  type ModelDiscoveryDrawerLabels,
  type ModelNameConflict,
} from '@shared/domain/models/model-draft'
import type { ImportDraft, ModelDraftItem } from '@shared/domain/import/model-draft'
import type { ImportDiscoveryFilter } from '@shared/routing/import-route'

import { useT } from '../../app/i18n'
import { ChannelIcon } from '../../components/ChannelIcon'
import { ContentPanel } from '../../components/ContentPanel'
import { InlineNotice } from '../../components/InlineNotice'
import { SectionHeader } from '../../components/SectionHeader'
import { StickySaveBar } from '../../components/StickySaveBar'
import { Button, Icon, HStack, Text } from '@astryxdesign/core'
import { ChannelPresetPicker } from '../../components/ChannelPresetPicker'
import { CredentialTextarea } from './CredentialTextarea'
import { ImportConnectionSection } from './ImportConnectionSection'
import { BaseURLSuggestionNotice } from './BaseURLSuggestionNotice'
import { ModelAliasEditor, type ModelAliasEditorHandle } from '../models/ModelAliasEditor'
import { ModelDiscoveryDrawer } from '../models/ModelDiscoveryDrawer'
import { ModelPricingStatus } from '../models/ModelPricingStatus'
import type { ModelCandidate } from '@shared/control/resources/providers'
import type { RefObject } from 'react'

import { styles } from './newGroupImportStyles'

export type ImportStepState = 'pending' | 'active' | 'ready' | 'error' | 'optional'

function StepSummary({
  text,
  error,
  children,
}: {
  text: string
  error: boolean
  children?: React.ReactNode
}): React.JSX.Element | null {
  if (!text) return null
  return (
    <Text
      as="span"
      type="inherit"
      xstyle={[styles.stepSummary, error ? styles.stepSummaryError : null]}
    >
      {children}
      <Text as="span" type="inherit">
        {text}
      </Text>
    </Text>
  )
}

function StepBody({ children }: { children: React.ReactNode }): React.JSX.Element {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.stepBody}>
      {children}
    </Text>
  )
}

function StepSectionHeader({
  headingId,
  step,
  title,
  optional,
  actions,
}: {
  headingId: string
  step: number
  title: string
  optional: boolean
  actions: React.ReactNode
}): React.JSX.Element {
  const t = useT()
  return (
    <SectionHeader
      headingId={headingId}
      step={step}
      title={
        <>
          {title}
          <Text
            as="span"
            type="inherit"
            xstyle={[
              styles.requirement,
              optional ? styles.requirementOptional : styles.requirementRequired,
            ]}
          >
            {t(optional ? 'import.optional' : 'import.required')}
          </Text>
        </>
      }
      actions={actions}
    />
  )
}

function StepSection({
  state,
  labelledBy,
  extraStyle,
  children,
}: {
  state: ImportStepState
  labelledBy: string
  extraStyle?: stylex.StyleXStyles
  children: React.ReactNode
}): React.JSX.Element {
  return (
    <ContentPanel>
      <section
        {...stylex.props(styles.step, extraStyle)}
        data-state={state}
        aria-labelledby={labelledBy}
      >
        {children}
      </section>
    </ContentPanel>
  )
}

function ModelDraftActions({
  showDiscovery,
  discoveryLoading,
  canDiscover,
  addDisabled,
  onDiscover,
  onAdd,
  xstyle,
}: {
  showDiscovery?: boolean
  discoveryLoading: boolean
  canDiscover: boolean
  addDisabled: boolean
  onDiscover: () => void
  onAdd: () => void
  xstyle: stylex.StyleXStyles
}) {
  const t = useT()
  return (
    <Text as="div" type="inherit" display="block" xstyle={xstyle}>
      {showDiscovery && (
        <Button
          variant="secondary"
          size="sm"
          isLoading={discoveryLoading}
          isDisabled={!canDiscover}
          icon={<Icon icon={RefreshCw} size="sm" />}
          label={t('import.discover')}
          onClick={onDiscover}
        />
      )}
      <Button
        variant="secondary"
        size="sm"
        isDisabled={addDisabled}
        icon={<Icon icon={Plus} size="sm" />}
        label={t('import.models.add')}
        onClick={onAdd}
      />
    </Text>
  )
}

export function ChannelStep(props: {
  draft: ImportDraft
  channel: ChannelDto | null
  channels: ChannelDto[]
  loading: boolean
  error: boolean
  stepState: ImportStepState
  stepSummary: string
  visibleParamError: string
  paramErrors: Record<string, string>
  siteAccessToken: string
  baseURLSuggestion: ModelDiscoveryBaseURLSuggestion | null
  disabled: boolean
  onRetryChannels: () => void
  onSelectChannel: (channel: ChannelDto) => void
  onParamChange: (key: string, value: string) => void
  onParamBlur: (key: string) => void
  onProxyChange: (proxy: ImportDraft['proxy']) => void
  onBaseURLSuggestion: (value: string) => void
  onNameChange: (value: string) => void
  onProviderUrlChange: (value: string) => void
  onSiteUserIdChange: (value: string) => void
  onSiteAccessTokenChange: (value: string) => void
}): React.JSX.Element {
  const t = useT()
  return (
    <StepSection state={props.stepState} labelledBy="import-channel-step-heading">
      <Text as="div" type="inherit" display="block" xstyle={styles.stepHeader}>
        <StepSectionHeader
          headingId="import-channel-step-heading"
          step={1}
          title={t('import.steps.channel.title')}
          optional={false}
          actions={
            <StepSummary text={props.stepSummary} error={Boolean(props.visibleParamError)}>
              {props.channel && !props.visibleParamError ? (
                <ChannelIcon icon={props.channel.icon} mark={props.channel.mark} />
              ) : undefined}
            </StepSummary>
          }
        />
      </Text>

      <StepBody>
        <ChannelPresetPicker
          value={props.draft.channel_id}
          channels={props.channels}
          selectedChannel={props.channel}
          loading={props.loading}
          error={props.error}
          disabled={props.disabled}
          hideHeader
          compact
          onSelect={props.onSelectChannel}
          onRetry={props.onRetryChannels}
        />

        <ImportConnectionSection
          channel={props.channel}
          name={props.draft.name}
          providerUrl={props.draft.provider_url}
          siteUserId={props.draft.site_user_id}
          siteAccessToken={props.siteAccessToken}
          onSiteUserIdChange={props.onSiteUserIdChange}
          onSiteAccessTokenChange={props.onSiteAccessTokenChange}
          params={props.draft.params}
          proxy={props.draft.proxy}
          paramErrors={props.paramErrors}
          baseURLSuggestion={props.baseURLSuggestion}
          onApplyBaseURLSuggestion={props.onBaseURLSuggestion}
          disabled={props.disabled}
          onNameChange={props.onNameChange}
          onProviderUrlChange={props.onProviderUrlChange}
          onParamChange={props.onParamChange}
          onProxyChange={props.onProxyChange}
          onParamBlur={props.onParamBlur}
        />
      </StepBody>
    </StepSection>
  )
}

export function CredentialsStep(props: {
  draft: ImportDraft
  channel: ChannelDto | null
  title: string
  stepState: ImportStepState
  stepSummary: string
  parsedSuccess: boolean
  disabled: boolean
  onChange: (value: string) => void
}): React.JSX.Element {
  const t = useT()
  return (
    <StepSection
      state={props.stepState}
      labelledBy="import-credentials-step-heading"
      extraStyle={styles.credentialsStep}
    >
      <Text as="div" type="inherit" display="block" xstyle={styles.stepHeader}>
        <StepSectionHeader
          headingId="import-credentials-step-heading"
          step={2}
          title={props.title}
          optional={false}
          actions={<StepSummary text={props.stepSummary} error={props.stepState === 'error'} />}
        />
      </Text>

      <StepBody>
        <CredentialTextarea
          value={props.draft.credentials}
          channel={props.channel}
          disabled={props.disabled}
          hideHeader
          compact
          rows={3}
          onChange={props.onChange}
        />
        {props.parsedSuccess && (
          <InlineNotice tone="neutral" appearance="hint">
            {t('import.connection.connectionParsed')}
          </InlineNotice>
        )}
      </StepBody>
    </StepSection>
  )
}

export function ModelsStep({
  models,
  stepState,
  stepSummary,
  showDiscovery,
  discoveryLoading,
  canDiscover,
  disabled,
  hasVisibleErrors,
  modelTouch,
  conflicts,
  labels,
  editorRef,
  modelSearch,
  onDiscover,
  onAddManual,
  onCreateManualRow,
  onModelsChange,
  onSearchChange,
}: {
  models: ModelDraftItem[]
  stepState: ImportStepState
  stepSummary: string
  showDiscovery: boolean
  discoveryLoading: boolean
  canDiscover: boolean
  disabled: boolean
  hasVisibleErrors: boolean
  modelTouch?: ModelTouch
  conflicts: ModelNameConflict[]
  labels: ModelAliasEditorLabels
  editorRef: RefObject<ModelAliasEditorHandle | null>
  modelSearch: string
  onDiscover: () => void
  onAddManual: () => void
  onCreateManualRow: () => ModelDraftItem
  onModelsChange: (models: ModelDraftItem[]) => void
  onSearchChange: (value: string) => void
}): React.JSX.Element {
  const t = useT()
  return (
    <StepSection state={stepState} labelledBy="import-models-heading">
      <Text as="div" type="inherit" display="block" xstyle={styles.stepHeader}>
        <StepSectionHeader
          headingId="import-models-heading"
          step={3}
          title={t('import.steps.models.title')}
          optional
          actions={<StepSummary text={stepSummary} error={hasVisibleErrors} />}
        />
      </Text>

      <Text
        as="div"
        type="inherit"
        display="block"
        id="import-models-content"
        xstyle={[styles.stepBody, styles.modelsBody]}
      >
        {models.length === 0 && (
          <HStack xstyle={styles.modelsEmpty}>
            <Text as="span" type="inherit">
              {t('import.models.empty')}
            </Text>
            <ModelDraftActions
              showDiscovery={showDiscovery}
              discoveryLoading={discoveryLoading}
              canDiscover={canDiscover}
              addDisabled={disabled}
              onDiscover={onDiscover}
              onAdd={onAddManual}
              xstyle={styles.modelsActions}
            />
          </HStack>
        )}

        {models.length > 0 && (
          <ModelDraftActions
            showDiscovery={showDiscovery}
            discoveryLoading={discoveryLoading}
            canDiscover={canDiscover}
            addDisabled={disabled}
            onDiscover={onDiscover}
            onAdd={onAddManual}
            xstyle={styles.modelsToolbar}
          />
        )}

        {models.length > 0 && (
          <Text as="div" type="inherit" display="block" xstyle={styles.modelEditor}>
            <ModelAliasEditor
              ref={editorRef}
              value={models}
              conflicts={conflicts}
              labels={labels}
              createRow={onCreateManualRow}
              disabled={disabled}
              search={modelSearch}
              addable={false}
              modelTouch={modelTouch}
              renderThirdColumn={(item) => (
                <ModelPricingStatus
                  status={item.pricing_status}
                  labels={{
                    pending: t('import.models.pricing.pending'),
                    configured: t('import.models.pricing.configured'),
                  }}
                />
              )}
              onChange={onModelsChange}
              onSearchChange={onSearchChange}
            />
          </Text>
        )}
      </Text>
    </StepSection>
  )
}

export function DiscoveryDrawer(props: {
  open: boolean
  candidates: ModelCandidate[]
  currentIds: string[]
  loading: boolean
  error: string
  labels: ModelDiscoveryDrawerLabels
  dismissible: boolean
  search: string
  filter: ImportDiscoveryFilter
  suggestion: ModelDiscoveryBaseURLSuggestion | null
  currentBaseURL: string
  disabled: boolean
  onOpenChange: (open: boolean) => void
  onSearchChange: (value: string) => void
  onFilterChange: (filter: ImportDiscoveryFilter) => void
  onRetry: () => void
  onConfirm: (candidates: ModelCandidate[]) => void
  onApplySuggestion: (value: string) => void
  onDismissSuggestion: () => void
}): React.JSX.Element {
  return (
    <ModelDiscoveryDrawer
      open={props.open}
      candidates={props.candidates}
      currentIds={props.currentIds}
      loading={props.loading}
      error={props.error}
      diagnostic={
        props.suggestion ? (
          <BaseURLSuggestionNotice
            suggestion={props.suggestion}
            currentBaseURL={props.currentBaseURL}
            disabled={props.disabled}
            onApply={props.onApplySuggestion}
            onDismiss={props.onDismissSuggestion}
          />
        ) : null
      }
      labels={props.labels}
      dismissible={props.dismissible}
      search={props.search}
      filter={props.filter}
      onOpenChange={props.onOpenChange}
      onSearchChange={props.onSearchChange}
      onFilterChange={props.onFilterChange}
      onRetry={props.onRetry}
      onConfirm={props.onConfirm}
    />
  )
}

export function CreateSaveBar(props: {
  pending: boolean
  canCreate: boolean
  dirty: boolean
  indeterminate: boolean
  title: string
  description: string
  onCreate: () => void
}): React.JSX.Element {
  const t = useT()
  return (
    <StickySaveBar
      appearance="ledger"
      xstyle={styles.saveBar}
      alwaysVisible
      dirty={props.dirty}
      pending={props.pending}
      status={props.canCreate ? 'saved' : props.indeterminate ? 'indeterminate' : 'idle'}
      statusContent={
        <HStack xstyle={styles.createStatus}>
          <strong>{props.title}</strong>
          {props.description && (
            <Text as="span" type="inherit">
              {props.description}
            </Text>
          )}
        </HStack>
      }
      actions={
        <Button
          size="sm"
          isLoading={props.pending}
          isDisabled={!props.canCreate}
          label={t('import.create')}
          endContent={<Icon icon={ArrowRight} size="sm" />}
          onClick={props.onCreate}
        />
      }
    />
  )
}

export function SubmissionError({
  message,
  canLocate,
  errorRef,
  onLocate,
}: {
  message: string
  canLocate: boolean
  errorRef: RefObject<HTMLDivElement | null>
  onLocate: () => void
}): React.JSX.Element | null {
  const t = useT()
  if (!message) return null
  return (
    <Text
      as="div"
      type="inherit"
      display="block"
      ref={errorRef}
      xstyle={styles.error}
      tabIndex={-1}
    >
      <InlineNotice tone="danger" appearance="ledger">
        <Text as="span" type="inherit" xstyle={styles.errorContent}>
          <Text as="span" type="inherit">
            {message}
          </Text>
          {canLocate && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              xstyle={styles.linkButton}
              label={t('import.models.locateFirstInvalid')}
              onClick={onLocate}
            />
          )}
        </Text>
      </InlineNotice>
    </Text>
  )
}
