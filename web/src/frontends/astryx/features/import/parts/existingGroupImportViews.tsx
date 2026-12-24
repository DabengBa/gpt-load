import * as stylex from '@stylexjs/stylex'
import {
  Button,
  Selector,
  Skeleton,
  Heading,
  VStack,
  HStack,
  Stack,
  Text,
} from '@astryxdesign/core'
import type { ReactNode, Ref } from 'react'

import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'
import type { MessageId } from '@shared/i18n/message-ids'

import { InlineNotice } from '../../../components/InlineNotice'
import { CredentialTextarea, type CredentialTextareaProps } from '../CredentialTextarea'
import { ImportOperationNotice } from '../ImportOperationNotice'
import { styles } from './existingGroupImportStyles'

export function ExistingGroupIntro({ message }: { message: string }) {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.intro}>
      <InlineNotice tone="neutral" appearance="ledger-hint" glyph="i">
        {message}
      </InlineNotice>
    </Text>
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
  onRetry: () => void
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
        <HStack xstyle={styles.sectionActions}>
          {groupCount !== undefined && (
            <Text as="span" type="inherit" xstyle={styles.groupCount}>
              {groupCount}
            </Text>
          )}
        </HStack>
      </VStack>
      <Text
        as="div"
        type="inherit"
        display="block"
        role="status"
        aria-live="polite"
        xstyle={refreshing ? styles.refreshVisible : styles.refreshHidden}
      >
        {refreshing ? refreshingMessage : ''}
      </Text>
      {loading ? (
        <Stack role="status" aria-label={loadingLabel} xstyle={styles.skeleton}>
          <Skeleton height={64} radius={2} />
        </Stack>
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
  onRetry: () => void
}) {
  return (
    <HStack xstyle={styles.queryError}>
      <InlineNotice tone="danger">{message}</InlineNotice>
      <Button variant="secondary" size="sm" label={retryLabel} onClick={onRetry} />
    </HStack>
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
  onSelect: (value: string) => void
  meta?: ReactNode
  missing?: ReactNode
}) {
  return (
    <>
      <Stack xstyle={styles.targetBody}>
        <Selector
          label={label}
          options={[{ value: placeholder, label: placeholderLabel }, ...options]}
          value={value}
          size="sm"
          isDisabled={disabled}
          onChange={onSelect}
        />
        {meta}
      </Stack>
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
  previewLabel: (url: string) => string
}) {
  return (
    <HStack xstyle={styles.groupMeta}>
      <strong {...stylex.props(styles.groupMetaTitle)}>{title}</strong>
      <Text as="span" type="inherit">
        {unchangedLabel}
      </Text>
      {modelListURL && (
        <Text as="span" type="inherit" data-gptload-mono>
          {previewLabel(modelListURL)}
        </Text>
      )}
    </HStack>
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
    <Text as="div" type="inherit" display="block" xstyle={styles.credentials}>
      <InlineNotice tone="info">{message}</InlineNotice>
      <Button variant="secondary" size="sm" label={manageLabel} href={manageHref} />
    </Text>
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
  onTest: () => void
  testStatus: 'success' | 'error' | null
  statusMessage: string
  suggestion: ModelDiscoveryBaseURLSuggestion | null
  suggestionTone: 'success' | 'warning'
  suggestionMessage: string
  openSettingsLabel: string
  openSettingsHref: string
}) {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.credentials}>
      <CredentialTextarea {...textarea} />
      {testable && (
        <HStack xstyle={styles.testRow}>
          <Button
            variant="secondary"
            size="sm"
            isLoading={testPending}
            isDisabled={testDisabled}
            label={testLabel}
            onClick={onTest}
          />
        </HStack>
      )}
      {testStatus !== null && (
        <InlineNotice tone={testStatus === 'success' ? 'success' : 'danger'}>
          {statusMessage}
        </InlineNotice>
      )}
      {suggestion !== null && (
        <Stack xstyle={styles.suggestion}>
          <InlineNotice tone={suggestionTone}>{suggestionMessage}</InlineNotice>
          <Button variant="secondary" size="sm" label={openSettingsLabel} href={openSettingsHref} />
        </Stack>
      )}
    </Text>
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
  onRetry: () => void
  onAbandon: () => void
}) {
  return (
    <HStack xstyle={styles.notice}>
      <ImportOperationNotice
        messageKey={noticeKey}
        resourceIdentity={resourceIdentity}
        canRetry={canRetry}
        canAbandon={canAbandon}
        pending={pending}
        onRetry={onRetry}
        onAbandon={onAbandon}
      />
    </HStack>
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
    <Text
      as="div"
      type="inherit"
      display="block"
      ref={errorRef}
      xstyle={styles.error}
      tabIndex={-1}
    >
      <InlineNotice tone="danger">{message}</InlineNotice>
    </Text>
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
  onSubmit: () => void
}) {
  return (
    <footer {...stylex.props(styles.actions)}>
      <Text
        as="div"
        type="inherit"
        display="block"
        aria-live="polite"
        xstyle={styles.actionsSummary}
      >
        <strong {...stylex.props(styles.actionsSummaryTitle)}>{summary}</strong>
        <Text as="span" type="inherit" xstyle={styles.actionsSummaryHelp}>
          {help}
        </Text>
      </Text>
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
