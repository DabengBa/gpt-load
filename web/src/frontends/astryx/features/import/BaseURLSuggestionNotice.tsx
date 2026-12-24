import { Button, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'

import type { ModelDiscoveryBaseURLSuggestion } from '@shared/control/resources/groups'
import { classifyBaseURLSuggestion } from '@shared/lib/upstream-base-url'

import { useT } from '../../app/i18n'
import { InlineNotice } from '../../components/InlineNotice'

const styles = stylex.create({
  disabledReason: {
    margin: 0,
    marginTop: '4px',
    color: 'var(--color-text-faint)',
    fontSize: 'var(--text-meta)',
  },
})

export interface BaseURLSuggestionNoticeProps {
  suggestion: ModelDiscoveryBaseURLSuggestion
  /** Base URL currently in the draft; the notice hides once it matches. */
  currentBaseURL: string
  disabled?: boolean
  onApply: (baseURL: string) => void
  onDismiss?: () => void
}

/**
 * Shows the base URL the backend verified after the original target returned no
 * models. Applying is always an explicit click: discovery never edits the draft
 * address on its own.
 */
export function BaseURLSuggestionNotice({
  suggestion,
  currentBaseURL,
  disabled,
  onApply,
  onDismiss,
}: BaseURLSuggestionNoticeProps) {
  const t = useT()
  if (currentBaseURL.trim() === suggestion.base_url) return null
  const status = String(suggestion.status_code)
  const verified = classifyBaseURLSuggestion(suggestion.status_code) === 'verified'
  return (
    <>
      <InlineNotice
        tone={verified ? 'success' : 'warning'}
        action={
          <>
            {onDismiss && (
              <Button
                variant="ghost"
                size="sm"
                label={t('import.connection.baseURLSuggestionKeep')}
                onClick={onDismiss}
              />
            )}
            <Button
              variant="secondary"
              size="sm"
              isDisabled={disabled}
              label={t('import.connection.baseURLSuggestionApply')}
              onClick={() => onApply(suggestion.base_url)}
            />
          </>
        }
      >
        {verified
          ? t('import.connection.baseURLSuggestionVerified', {
              url: suggestion.base_url,
              status,
            })
          : t('import.connection.baseURLSuggestionUnverified', {
              url: suggestion.base_url,
              status,
            })}
      </InlineNotice>
      {disabled && (
        <Text as="p" display="block" xstyle={styles.disabledReason}>
          {t('import.connection.baseURLSuggestionApplyDisabled')}
        </Text>
      )}
    </>
  )
}
