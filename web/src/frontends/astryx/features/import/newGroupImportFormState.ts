import type { ModelTouch } from '../models/use-model-alias-editor'
import { useState, type Dispatch, type SetStateAction } from 'react'

import type { CredentialValidationData } from '@shared/control/resources/groups'
import type { ImportDraft } from '@shared/domain/import/model-draft'
import type { SharedRouteQuery } from '@shared/routing/route-query'
import { parseImportRouteQuery } from '@shared/routing/import-route'
import { useUnsavedChanges } from '../../app/use-unsaved-changes'
import { cloneDraft, freshDraft } from './newGroupImportDraft'

export interface ImportFormState {
  baselineJson: string
  setBaselineJson: (value: string) => void
  paramTouched: Record<string, boolean>
  setParamTouched: Dispatch<SetStateAction<Record<string, boolean>>>
  modelTouch: ModelTouch
  revealAllModelErrors: boolean
  setRevealAllModelErrors: (value: boolean) => void
  autoFilledSkip: boolean
  setAutoFilledSkip: (value: boolean) => void
  connectionUnsupported: boolean
  setConnectionUnsupported: (value: boolean) => void
  unsavedChanges: ReturnType<typeof useUnsavedChanges>
}

export function useImportFormState(options: {
  initialDraft?: ImportDraft | null
  draft: ImportDraft
  siteAccessToken: string
  completed: boolean
  mutationPending: boolean
  setDraft: (updater: (current: ImportDraft) => ImportDraft) => void
  setErrorKey: (key: string) => void
  setCredentialValidation: (value: CredentialValidationData | null) => void
}): ImportFormState {
  const [baselineJson, setBaselineJson] = useState(() => JSON.stringify(freshDraft()))
  const [paramTouched, setParamTouched] = useState<Record<string, boolean>>({})
  const [touched, setTouched] = useState<Pick<ModelTouch, 'id' | 'alias'>>(() => ({
    id: new Set(),
    alias: new Set(),
  }))
  const modelTouch: ModelTouch = {
    ...touched,
    touch(field, key) {
      setTouched((previous) =>
        previous[field].has(key)
          ? previous
          : {
              ...previous,
              [field]: new Set(previous[field]).add(key),
            },
      )
    },
  }
  const [revealAllModelErrors, setRevealAllModelErrors] = useState(false)
  const [autoFilledSkip, setAutoFilledSkip] = useState(false)
  const [connectionUnsupported, setConnectionUnsupported] = useState(false)
  const [seenInitialDraftJson, setSeenInitialDraftJson] = useState(() =>
    options.initialDraft ? JSON.stringify(options.initialDraft) : '',
  )

  const nextInitialDraftJson = options.initialDraft ? JSON.stringify(options.initialDraft) : ''
  if (options.initialDraft && nextInitialDraftJson !== seenInitialDraftJson) {
    setSeenInitialDraftJson(nextInitialDraftJson)
    const draftJson = JSON.stringify(options.draft)
    if (draftJson === baselineJson || draftJson === seenInitialDraftJson) {
      options.setDraft(() => cloneDraft(options.initialDraft!))
      setParamTouched({})
      options.setErrorKey('')
      options.setCredentialValidation(null)
    }
  }

  const dirty =
    !options.completed &&
    (JSON.stringify(options.draft) !== baselineJson || options.siteAccessToken !== '')

  const unsavedChanges = useUnsavedChanges({
    dirty,
    blocked: options.mutationPending,
    allowRouteUpdate: (current, next) =>
      next.pathname === current.pathname &&
      parseImportRouteQuery(next.search as SharedRouteQuery).mode === 'new' &&
      parseImportRouteQuery(current.search as SharedRouteQuery).mode === 'new',
  })

  return {
    baselineJson,
    setBaselineJson,
    paramTouched,
    setParamTouched,
    modelTouch,
    revealAllModelErrors,
    setRevealAllModelErrors,
    autoFilledSkip,
    setAutoFilledSkip,
    connectionUnsupported,
    setConnectionUnsupported,
    unsavedChanges,
  }
}
