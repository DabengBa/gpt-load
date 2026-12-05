import { useEffect, useRef } from 'react'

import { type ImportDraft } from '@shared/domain/import/model-draft'

import { cloneDraft } from './newGroupImportDraft'
import type { useNewGroupImportState } from './useNewGroupImportState'

export function useNewGroupImportRecovery({
  completed,
  createOperation,
  draft,
  services,
}: Pick<
  ReturnType<typeof useNewGroupImportState>,
  'completed' | 'createOperation' | 'draft' | 'services'
>) {
  // Classic recovery.register: prefer the stable operation draft, else the live form.
  const recoveryDraftRef = useRef(() => null as ImportDraft | null)
  useEffect(() => {
    recoveryDraftRef.current = () => {
      if (completed) return null
      const stableDraft = createOperation.getSnapshot().operation?.payload.draft
      return stableDraft?.mode === 'new'
        ? cloneDraft(stableDraft as ImportDraft)
        : cloneDraft(draft)
    }
  })
  useEffect(
    () => services.importRecovery.register(() => recoveryDraftRef.current()),
    [services.importRecovery],
  )
}
