import type { ImportDraft } from '@shared/domain/import/model-draft'
import { NewGroupImportView } from './NewGroupImportView'
import { useNewGroupImportState, useNewGroupImportFields } from './useNewGroupImportState'
import {
  useNewGroupImportOperationStatus,
  useNewGroupDiscoveryRefs,
  newGroupImportPresentation,
} from './newGroupImportPresentation'
import { useNewGroupImportRecovery } from './useNewGroupImportRecovery'
import {
  newGroupDiscoveryReset,
  useNewGroupImportNavigation,
  newGroupImportFieldActions,
  newGroupConnectionMapping,
  newGroupImportDiscoveryActions,
} from './newGroupImportEditing'
import { newGroupCreateExecution, newGroupCreateActions } from './newGroupImportCreate'
import { useNewGroupImportEffects } from './useNewGroupImportEffects'

/**
 * Classic features/import/NewGroupImport.vue — three-step create flow:
 * channel preset → API/cloud credentials →
 * model draft, then a stable idempotent create operation with same-target
 * conflict recovery and sessionStorage draft recovery.
 */
export function useNewGroupImport({ initialDraft }: { initialDraft?: ImportDraft | null }) {
  const state = useNewGroupImportState({ initialDraft })
  const fields = useNewGroupImportFields({ ...state })
  const operationStatus = useNewGroupImportOperationStatus({ ...state })
  const discoveryRefs = useNewGroupDiscoveryRefs()
  const presentation = newGroupImportPresentation({ ...state, ...fields, ...operationStatus })
  useNewGroupImportRecovery({ ...state })
  const discoveryReset = newGroupDiscoveryReset({ ...discoveryRefs, ...fields })
  const navigation = useNewGroupImportNavigation({ ...state })
  const fieldActions = newGroupImportFieldActions({
    ...fields,
    ...operationStatus,
    ...state,
    ...navigation,
  })
  const connectionMapping = newGroupConnectionMapping({
    ...fields,
    ...state,
    ...fieldActions,
    ...presentation,
  })
  const discoveryActions = newGroupImportDiscoveryActions({
    ...connectionMapping,
    ...presentation,
    ...fields,
    ...navigation,
    ...discoveryRefs,
    ...operationStatus,
    ...fieldActions,
    ...state,
    ...discoveryReset,
  })
  const createExecution = newGroupCreateExecution({ ...state, ...fields })
  const createActions = newGroupCreateActions({
    ...state,
    ...presentation,
    ...connectionMapping,
    ...discoveryReset,
    ...fields,
    ...createExecution,
    ...operationStatus,
  })
  useNewGroupImportEffects({
    ...state,
    ...discoveryReset,
    ...discoveryRefs,
    ...fields,
    ...discoveryActions,
    ...navigation,
    ...presentation,
    ...operationStatus,
    ...connectionMapping,
  })

  return {
    ...operationStatus,
    ...presentation,
    ...fieldActions,
    ...discoveryActions,
    ...createActions,
    ...navigation,
    ...fields,
    draft: state.draft,
    siteAccessToken: state.siteAccessToken,
    setDraft: state.setDraft,
    setSiteAccessToken: state.setSiteAccessToken,
    routeState: state.routeState,
    t: state.t,
  }
}

export function NewGroupImport(props: { initialDraft?: ImportDraft | null }) {
  return <NewGroupImportView {...useNewGroupImport(props)} />
}
