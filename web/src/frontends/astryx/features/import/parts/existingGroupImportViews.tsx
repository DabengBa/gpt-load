import {
  Button,
  Divider,
  Heading,
  Selector,
  Skeleton,
  Stack,
  Text,
  VisuallyHidden,
} from '@astryxdesign/core'
import type { ReactNode, Ref } from 'react'

import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'
import type { MessageId } from '@shared/i18n/message-ids'

import { InlineNotice } from '../../../components/InlineNotice'
import { CredentialTextarea, type CredentialTextareaProps } from '../CredentialTextarea'
import { ImportOperationNotice } from '../ImportOperationNotice'

export function ExistingGroupIntro({ message }: { message: string }) {
  return (
    <InlineNotice tone="neutral" appearance="ledger-hint" glyph="i">
      {message}
    </InlineNotice>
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
    <Stack as="section" direction="vertical" gap={3} aria-labelledby="existing-target-heading">
      <Stack as="header" direction="horizontal" align="center" justify="between" gap={2} wrap="wrap">
        <Heading level={2} id="existing-target-heading">
          {title}
        </Heading>
        {groupCount !== undefined && (
          <Text as="span" type="supporting" color="secondary">
            {groupCount}
          </Text>
        )}
      </Stack>
      {refreshing ? (
        <Text as="div" type="supporting" color="secondary" display="block" role="status" aria-live="polite">
          {refreshingMessage}
        </Text>
      ) : (
        <VisuallyHidden>
          <Text as="span" type="inherit" role="status" aria-live="polite">
            {''}
          </Text>
        </VisuallyHidden>
      )}
      {loading ? (
        <Stack direction="vertical" role="status" aria-label={loadingLabel}>
          <Skeleton height={64} radius={2} />
        </Stack>
      ) : queryError ? (
        <ExistingGroupQueryError
          message={failedMessage}
          retryLabel={retryLabel}
          onRetry={onRetry}
        />
      ) : (
        <Stack direction="vertical" gap={2}>
          {stale && <InlineNotice tone="warning">{staleMessage}</InlineNotice>}
          {empty && <InlineNotice tone="info">{emptyMessage}</InlineNotice>}
          {children}
        </Stack>
      )}
      <Divider />
    </Stack>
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
    <InlineNotice
      tone="danger"
      action={<Button variant="secondary" size="sm" label={retryLabel} onClick={onRetry} />}
    >
      {message}
    </InlineNotice>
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
    <Stack direction="vertical" gap={2}>
      <Selector
        label={label}
        options={[{ value: placeholder, label: placeholderLabel }, ...options]}
        value={value}
        size="sm"
        isDisabled={disabled}
        onChange={onSelect}
      />
      {meta}
      {missing}
    </Stack>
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
    <Stack direction="horizontal" align="center" gap={2} wrap="wrap">
      <strong>{title}</strong>
      <Text as="span" type="supporting" color="secondary">
        {unchangedLabel}
      </Text>
      {modelListURL && (
        <Text as="span" type="supporting" color="secondary" data-gptload-mono>
          {previewLabel(modelListURL)}
        </Text>
      )}
    </Stack>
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
    <InlineNotice
      tone="info"
      action={<Button variant="secondary" size="sm" label={manageLabel} href={manageHref} />}
    >
      {message}
    </InlineNotice>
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
    <Stack direction="vertical" gap={3}>
      <CredentialTextarea {...textarea} />
      {testable && (
        <Stack direction="horizontal" align="center" gap={2}>
          <Button
            variant="secondary"
            size="sm"
            isLoading={testPending}
            isDisabled={testDisabled}
            label={testLabel}
            onClick={onTest}
          />
        </Stack>
      )}
      {testStatus !== null && (
        <InlineNotice tone={testStatus === 'success' ? 'success' : 'danger'}>
          {statusMessage}
        </InlineNotice>
      )}
      {suggestion !== null && (
        <InlineNotice
          tone={suggestionTone}
          action={
            <Button
              variant="secondary"
              size="sm"
              label={openSettingsLabel}
              href={openSettingsHref}
            />
          }
        >
          {suggestionMessage}
        </InlineNotice>
      )}
    </Stack>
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
    <ImportOperationNotice
      messageKey={noticeKey}
      resourceIdentity={resourceIdentity}
      canRetry={canRetry}
      canAbandon={canAbandon}
      pending={pending}
      onRetry={onRetry}
      onAbandon={onAbandon}
    />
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
    <Text as="div" type="inherit" display="block" ref={errorRef} tabIndex={-1}>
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
    <Stack as="footer" direction="horizontal" align="center" justify="between" gap={3} wrap="wrap">
      <Stack direction="vertical" gap={1} aria-live="polite">
        <strong>{summary}</strong>
        <Text as="span" type="supporting" color="secondary">
          {help}
        </Text>
      </Stack>
      <Button
        size="sm"
        isLoading={pending}
        isDisabled={!canSubmit}
        label={submitLabel}
        onClick={onSubmit}
      />
    </Stack>
  )
}
