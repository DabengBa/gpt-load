import * as stylex from '@stylexjs/stylex'
import { Button, Text } from '@astryxdesign/core'
import type { RefObject } from 'react'

import { useT } from '../../app/i18n'
import { StickySaveBar } from '../../components/StickySaveBar'
import type {
  GroupSettingsEditorHandle,
  GroupEditorState,
  GroupModelsEditorHandle,
} from './editor-handles'
import { getGroupModels, updateGroupConfiguration } from '@shared/control/resources/groups'
import { useAppServices } from '../../app/services'
import { ApiError } from '@shared/http/errors'

interface UnifiedSaveContext {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  groupId: number
  settingsEditor: GroupSettingsEditorHandle
  modelsEditor: GroupModelsEditorHandle
  settings: ReturnType<GroupSettingsEditorHandle['prepareCombined']>
  models: ReturnType<GroupModelsEditorHandle['prepareCombined']>
  onCombinedPendingChange: (pending: boolean) => void
}

interface UnifiedSaveViewProps {
  t: ReturnType<typeof useT>
  dirty: boolean
  pending: boolean
  invalid: boolean
  error: string
  status: 'idle' | 'saved' | 'error'
  errorActionLabel: string
  saved: boolean
  onErrorAction: () => void
  onDiscard: () => void
  onSave: () => void
}

function UnifiedSaveView({
  t,
  dirty,
  pending,
  invalid,
  error,
  status,
  errorActionLabel,
  saved,
  onErrorAction,
  onDiscard,
  onSave,
}: UnifiedSaveViewProps) {
  return (
    <StickySaveBar
      appearance="ledger"
      xstyle={styles.saveBar}
      compactOnMobile
      dirty={dirty}
      pending={pending}
      status={status}
      error={error}
      errorActionLabel={errorActionLabel}
      onErrorAction={onErrorAction}
      statusContent={
        <Text as="div" type="inherit" display="block" xstyle={styles.statusText}>
          <strong>
            {pending
              ? t('group.settings.saving')
              : saved
                ? t('group.settings.savedFeedback')
                : dirty
                  ? t('group.settings.unsaved')
                  : t('group.settings.saved')}
          </strong>
          {error ? (
            <Text as="span" type="inherit">{error}</Text>
          ) : (
            <Text as="span" type="inherit" xstyle={styles.statusNote}>{t('group.settings.saveNote')}</Text>
          )}
        </Text>
      }
      actions={
        <>
          <Button
            variant="ghost"
            size="sm"
            label={t('common.discard')}
            isDisabled={pending || !dirty}
            onClick={onDiscard}
          />
          <Button
            size="sm"
            label={t('group.settings.save')}
            isDisabled={pending || !dirty || invalid}
            onClick={onSave}
          />
        </>
      }
    />
  )
}

interface UnifiedSaveHandlersProps {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  groupId: number
  settingsState: GroupEditorState
  modelsState: GroupEditorState
  settingsEditorRef: RefObject<GroupSettingsEditorHandle | null>
  modelsEditorRef: RefObject<GroupModelsEditorHandle | null>
  onCombinedPendingChange: (pending: boolean) => void
}

interface UnifiedSavePresentation {
  dirty: boolean
  pending: boolean
  invalid: boolean
  error: string
  status: 'idle' | 'saved' | 'error'
  errorActionLabel: string
  saved: boolean
}

function deriveUnifiedSavePresentation({
  settingsState,
  modelsState,
  combinedPending,
  t,
}: {
  settingsState: GroupEditorState
  modelsState: GroupEditorState
  combinedPending: boolean
  t: ReturnType<typeof useT>
}): UnifiedSavePresentation {
  const dirty = settingsState.dirty || modelsState.dirty
  const pending = settingsState.pending || modelsState.pending || combinedPending
  const invalid =
    settingsState.invalid === true ||
    modelsState.invalid === true ||
    (modelsState.invalidRowCount ?? 0) > 0
  const error = settingsState.error || modelsState.error
  const saved = !dirty && (settingsState.saved || modelsState.saved)
  const status: 'idle' | 'saved' | 'error' = error ? 'error' : saved ? 'saved' : 'idle'
  const errorActionLabel = modelsState.invalidRowCount
    ? t('group.modelEditor.locateFirstInvalid')
    : ''
  return { dirty, pending, invalid, error, status, errorActionLabel, saved }
}

function useUnifiedSaveHandlers({
  apiClient,
  groupId,
  settingsState,
  modelsState,
  settingsEditorRef,
  modelsEditorRef,
  onCombinedPendingChange,
}: UnifiedSaveHandlersProps) {
  function saveUnified(confirmedEmpty = false): void {
    if (settingsState.dirty && modelsState.dirty) {
      const settingsEditor = settingsEditorRef.current
      const modelsEditor = modelsEditorRef.current
      const settings = settingsEditor?.prepareCombined()
      const models = modelsEditor?.prepareCombined()
      if (!settingsEditor || !modelsEditor || !settings || !models) return
      if (models.length === 0 && !confirmedEmpty) {
        modelsEditor.confirmCombinedEmpty(() => saveUnified(true))
        return
      }
      void runUnifiedSave({
        apiClient,
        groupId,
        settingsEditor,
        modelsEditor,
        settings,
        models,
        onCombinedPendingChange,
      })
      return
    }
    if (settingsState.dirty) settingsEditorRef.current?.requestSave()
    if (modelsState.dirty) modelsEditorRef.current?.requestSave()
  }

  function discardUnified(): void {
    if (settingsState.dirty) settingsEditorRef.current?.discard()
    if (modelsState.dirty) modelsEditorRef.current?.discard()
  }

  return { saveUnified, discardUnified }
}

async function runUnifiedSave(ctx: UnifiedSaveContext): Promise<void> {
  const {
    apiClient,
    groupId,
    settingsEditor,
    modelsEditor,
    settings,
    models,
    onCombinedPendingChange,
  } = ctx
  if (!settings || !models) return
  onCombinedPendingChange(true)
  try {
    const result = await updateGroupConfiguration(apiClient, groupId, settings, models)
    await settingsEditor.acceptCombined(result)
    const updatedModels = await getGroupModels(apiClient, groupId)
    await modelsEditor.acceptCombined(updatedModels)
  } catch (cause) {
    settingsEditor.failCombined(cause)
    // This validation response is known to precede any transaction commit.
    if (!(cause instanceof ApiError && cause.code === 'SITE_ROOT_CHANGE_CONFIRMATION_REQUIRED')) {
      await Promise.all([settingsEditor.recoverCombined(), modelsEditor.recoverCombined()])
    }
  } finally {
    onCombinedPendingChange(false)
  }
}

export interface GroupUnifiedSaveBarProps {
  groupId: number
  settingsState: GroupEditorState
  modelsState: GroupEditorState

  settingsEditorRef: RefObject<GroupSettingsEditorHandle | null>
  modelsEditorRef: RefObject<GroupModelsEditorHandle | null>
  combinedPending: boolean
  onCombinedPendingChange: (pending: boolean) => void
}

const styles = stylex.create({
  saveBar: {
    flexDirection: { default: null, '@media (max-width: 480px)': 'column' },
    alignItems: { default: null, '@media (max-width: 480px)': 'stretch' },
    borderRadius: 'var(--radius-control)',
    backgroundColor: 'var(--color-surface-raised)',
    backdropFilter: 'none',
    boxShadow: 'var(--shadow-overlay)',
  },
  statusText: {
    display: 'grid',
    minWidth: 0,
    fontSize: { default: null, '@media (max-width: 680px)': 'var(--text-sm)' },
  },
  statusNote: {
    display: { default: 'inline', '@media (max-width: 680px)': 'none' },
  },
})

/**
 * Unified-mode save bar: the single place that aggregates the settings and
 * models editors into one dirty/pending/invalid verdict and fans the actions
 * back out through their imperative handles. GroupDetailView keeps layout and
 * routing; this keeps the aggregation policy.
 */
export function GroupUnifiedSaveBar({
  groupId,
  settingsState,
  modelsState,

  settingsEditorRef,
  modelsEditorRef,
  combinedPending,
  onCombinedPendingChange,
}: GroupUnifiedSaveBarProps) {
  const t = useT()
  const { apiClient } = useAppServices()

  const { saveUnified, discardUnified } = useUnifiedSaveHandlers({
    apiClient,
    groupId,
    settingsState,
    modelsState,
    settingsEditorRef,
    modelsEditorRef,
    onCombinedPendingChange,
  })

  const presentation = deriveUnifiedSavePresentation({
    settingsState,
    modelsState,
    combinedPending,
    t,
  })
  if (!presentation.dirty && !presentation.pending && !presentation.error) return null

  return (
    <UnifiedSaveView
      t={t}
      {...presentation}
      onErrorAction={() => void modelsEditorRef.current?.focusFirstInvalid()}
      onDiscard={discardUnified}
      onSave={() => saveUnified()}
    />
  )
}
