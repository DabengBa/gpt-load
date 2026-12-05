import { useLayoutEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react'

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
  visibleModelInvalidIndexes: Set<number>
  setVisibleModelInvalidIndexes: (value: Set<number>) => void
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
  const [visibleModelInvalidIndexes, setVisibleModelInvalidIndexes] = useState<Set<number>>(
    new Set(),
  )
  const [revealAllModelErrors, setRevealAllModelErrors] = useState(false)
  const [autoFilledSkip, setAutoFilledSkip] = useState(false)
  const [connectionUnsupported, setConnectionUnsupported] = useState(false)
  const lastInitialDraftJsonRef = useRef(
    options.initialDraft ? JSON.stringify(options.initialDraft) : '',
  )

  useLayoutEffect(() => {
    if (!options.initialDraft) return
    const nextInitialDraftJson = JSON.stringify(options.initialDraft)
    const previousInitialDraftJson = lastInitialDraftJsonRef.current
    if (nextInitialDraftJson === previousInitialDraftJson) return
    lastInitialDraftJsonRef.current = nextInitialDraftJson
    const draftJson = JSON.stringify(options.draft)
    if (draftJson !== baselineJson && draftJson !== previousInitialDraftJson) return
    options.setDraft(() => cloneDraft(options.initialDraft!))
    setParamTouched({})
    options.setErrorKey('')
    options.setCredentialValidation(null)
  }, [baselineJson, options])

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
    visibleModelInvalidIndexes,
    setVisibleModelInvalidIndexes,
    revealAllModelErrors,
    setRevealAllModelErrors,
    autoFilledSkip,
    setAutoFilledSkip,
    connectionUnsupported,
    setConnectionUnsupported,
    unsavedChanges,
  }
}
