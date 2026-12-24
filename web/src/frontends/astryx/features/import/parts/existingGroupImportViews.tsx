import * as stylex from '@stylexjs/stylex'
import { Button, Selector, Skeleton, Heading, VStack } from '@astryxdesign/core'
import type { ReactNode, Ref } from 'react'

import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'
import type { MessageId } from '@shared/i18n/message-ids'

import { InlineNotice } from '../../../components/InlineNotice'
import { CredentialTextarea, type CredentialTextareaProps } from '../CredentialTextarea'
import { ImportOperationNotice } from '../ImportOperationNotice'
import { styles } from './existingGroupImportStyles'

export function ExistingGroupIntro({ message }: { message: string }) {
  return (
    <div {...stylex.props(styles.intro)}>
      <InlineNotice tone="neutral" appearance="ledger-hint" glyph="i">
        {message}
      </InlineNotice>
    </div>
  )
}

export function ExistingGroupTargetSection({
  title,
  groupCount,
  refreshing,
  refreshingMessage,
  loading,
  loadingLabel,
  queryError,
  failedMessage,
  retryLabel,
  onRetry,
  stale,
  staleMessage,
  empty,
  emptyMessage,
  children,
}: {
  title: string
  groupCount?: string
  refreshing: boolean
  refreshingMessage: string
  loading: boolean
  loadingLabel: string
  queryError: boolean
  failedMessage: string
  retryLabel: string
  onRetry(): void
  stale: boolean
  staleMessage: string
  empty: boolean
  emptyMessage: string
  children: ReactNode
}) {
  return (
    <section {...stylex.props(styles.target)} aria-labelledby="existing-target-heading">
      <VStack as="header" xstyle={styles.sectionHeader}>
        <Heading level={2} id="existing-target-heading" xstyle={styles.sectionTitle}>
          {title}
        </Heading>
        <div {...stylex.props(styles.sectionActions)}>
          {groupCount !== undefined && (
            <span {...stylex.props(styles.groupCount)}>{groupCount}</span>
          )}
        </div>
      </VStack>
      <div
        role="status"
        aria-live="polite"
        {...stylex.props(refreshing ? styles.refreshVisible : styles.refreshHidden)}
      >
        {refreshing ? refreshingMessage : ''}
      </div>
      {loading ? (
        <div role="status" aria-label={loadingLabel} {...stylex.props(styles.skeleton)}>
          <Skeleton height={64} radius={2} />
        </div>
      ) : queryError ? (
        <ExistingGroupQueryError
          message={failedMessage}
          retryLabel={retryLabel}
          onRetry={onRetry}
        />
      ) : (
        <>
          {stale && <InlineNotice tone="warning">{staleMessage}</InlineNotice>}
          {empty && <InlineNotice tone="info">{emptyMessage}</InlineNotice>}
          {children}
        </>
      )}
    </section>
  )
}

export function ExistingGroupQueryError({
  message,
  retryLabel,
  onRetry,
}: {
  message: string
  retryLabel: string
  onRetry(): void
}) {
  return (
    <div {...stylex.props(styles.queryError)}>
      <InlineNotice tone="danger">{message}</InlineNotice>
      <Button variant="secondary" size="sm" label={retryLabel} onClick={onRetry} />
    </div>
  )
}

export function ExistingGroupTargetBody({
  label,
  placeholder,
  placeholderLabel,
  options,
  value,
  disabled,
  onSelect,
  meta,
  missing,
}: {
  label: string
  placeholder: string
  placeholderLabel: string
  options: { value: string; label: string }[]
  value: string
  disabled: boolean
  onSelect(value: string): void
  meta?: ReactNode
  missing?: ReactNode
}) {
  return (
    <>
      <div {...stylex.props(styles.targetBody)}>
        <Selector
          label={label}
          options={[{ value: placeholder, label: placeholderLabel }, ...options]}
          value={value}
          size="sm"
          isDisabled={disabled}
          onChange={onSelect}
        />
        {meta}
      </div>
      {missing}
    </>
  )
}

export function ExistingGroupMeta({
  title,
  unchangedLabel,
  modelListURL,
  previewLabel,
}: {
  title: string
  unchangedLabel: string
  modelListURL: string | null
  previewLabel(url: string): string
}) {
  return (
    <div {...stylex.props(styles.groupMeta)}>
      <strong {...stylex.props(styles.groupMetaTitle)}>{title}</strong>
      <span>{unchangedLabel}</span>
      {modelListURL && <span data-gptload-mono>{previewLabel(modelListURL)}</span>}
    </div>
  )
}

export function ExistingGroupOccupiedNotice({
  message,
  manageLabel,
  manageHref,
}: {
  message: string
  manageLabel: string
  manageHref: string
}) {
  return (
    <div {...stylex.props(styles.credentials)}>
      <InlineNotice tone="info">{message}</InlineNotice>
      <Button variant="secondary" size="sm" label={manageLabel} href={manageHref} />
    </div>
  )
}

export function ExistingGroupCredentialsSection({
  textarea,
  testable,
  testLabel,
  testPending,
  testDisabled,
  onTest,
  testStatus,
  statusMessage,
  suggestion,
  suggestionTone,
  suggestionMessage,
  openSettingsLabel,
  openSettingsHref,
}: {
  textarea: CredentialTextareaProps
  testable: boolean
  testLabel: string
  testPending: boolean
  testDisabled: boolean
  onTest(): void
  testStatus: 'success' | 'error' | null
  statusMessage: string
  suggestion: ModelDiscoveryBaseURLSuggestion | null
  suggestionTone: 'success' | 'warning'
  suggestionMessage: string
  openSettingsLabel: string
  openSettingsHref: string
}) {
  return (
    <div {...stylex.props(styles.credentials)}>
      <CredentialTextarea {...textarea} />
      {testable && (
        <div {...stylex.props(styles.testRow)}>
          <Button
            variant="secondary"
            size="sm"
            isLoading={testPending}
            isDisabled={testDisabled}
            label={testLabel}
            onClick={onTest}
          />
        </div>
      )}
      {testStatus !== null && (
        <InlineNotice tone={testStatus === 'success' ? 'success' : 'danger'}>
          {statusMessage}
        </InlineNotice>
      )}
      {suggestion !== null && (
        <div {...stylex.props(styles.suggestion)}>
          <InlineNotice tone={suggestionTone}>{suggestionMessage}</InlineNotice>
          <Button variant="secondary" size="sm" label={openSettingsLabel} href={openSettingsHref} />
        </div>
      )}
    </div>
  )
}

export function ExistingGroupOperationNotice({
  noticeKey,
  resourceIdentity,
  canRetry,
  canAbandon,
  pending,
  onRetry,
  onAbandon,
}: {
  noticeKey: MessageId | ''
  resourceIdentity: string
  canRetry: boolean
  canAbandon: boolean
  pending: boolean
  onRetry(): void
  onAbandon(): void
}) {
  return (
    <div {...stylex.props(styles.notice)}>
      <ImportOperationNotice
        messageKey={noticeKey}
        resourceIdentity={resourceIdentity}
        canRetry={canRetry}
        canAbandon={canAbandon}
        pending={pending}
        onRetry={onRetry}
        onAbandon={onAbandon}
      />
    </div>
  )
}

export function ExistingGroupSubmissionError({
  message,
  errorRef,
}: {
  message: string
  errorRef: Ref<HTMLDivElement>
}) {
  return (
    <div ref={errorRef} {...stylex.props(styles.error)} tabIndex={-1}>
      <InlineNotice tone="danger">{message}</InlineNotice>
    </div>
  )
}
export function ExistingGroupFooter({
  summary,
  help,
  pending,
  canSubmit,
  submitLabel,
  onSubmit,
}: {
  summary: string
  help: string
  pending: boolean
  canSubmit: boolean
  submitLabel: string
  onSubmit(): void
}) {
  return (
    <footer {...stylex.props(styles.actions)}>
      <div aria-live="polite" {...stylex.props(styles.actionsSummary)}>
        <strong {...stylex.props(styles.actionsSummaryTitle)}>{summary}</strong>
        <span {...stylex.props(styles.actionsSummaryHelp)}>{help}</span>
      </div>
      <Button
        size="sm"
        isLoading={pending}
        isDisabled={!canSubmit}
        label={submitLabel}
        onClick={onSubmit}
      />
    </footer>
  )
}
