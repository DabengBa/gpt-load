import type { useNewGroupImport } from './NewGroupImport'
import { DiscoveryDrawer } from './newGroupImportSteps'

type DiscoveryProps = Pick<
  ReturnType<typeof useNewGroupImport>,
  | 'discoveryDrawerOpen'
  | 'discoveryCandidates'
  | 'currentModelIDs'
  | 'discoveryLoading'
  | 'discoveryError'
  | 'discoveryDrawerLabels'
  | 'routeState'
  | 'discoveryBaseURLSuggestion'
  | 'draft'
  | 'payloadLocked'
  | 'setPanel'
  | 'setDiscoverySearch'
  | 'setDiscoveryFilter'
  | 'requestDiscovery'
  | 'confirmCandidates'
  | 'applyBaseURLSuggestion'
  | 'setDiscoveryBaseURLSuggestion'
>

export function NewGroupImportDiscovery({
  discoveryDrawerOpen,
  discoveryCandidates,
  currentModelIDs,
  discoveryLoading,
  discoveryError,
  discoveryDrawerLabels,
  routeState,
  discoveryBaseURLSuggestion,
  draft,
  payloadLocked,
  setPanel,
  setDiscoverySearch,
  setDiscoveryFilter,
  requestDiscovery,
  confirmCandidates,
  applyBaseURLSuggestion,
  setDiscoveryBaseURLSuggestion,
}: DiscoveryProps) {
  return (
    <DiscoveryDrawer
      open={discoveryDrawerOpen}
      candidates={discoveryCandidates}
      currentIds={currentModelIDs}
      loading={discoveryLoading}
      error={discoveryError}
      labels={discoveryDrawerLabels}
      dismissible={!discoveryLoading}
      search={routeState.discoverySearch ?? ''}
      filter={routeState.discoveryFilter}
      suggestion={discoveryBaseURLSuggestion}
      currentBaseURL={draft.params.base_url ?? ''}
      disabled={payloadLocked}
      onOpenChange={(open) => setPanel(open ? 'discovery' : undefined)}
      onSearchChange={setDiscoverySearch}
      onFilterChange={setDiscoveryFilter}
      onRetry={requestDiscovery}
      onConfirm={confirmCandidates}
      onApplySuggestion={applyBaseURLSuggestion}
      onDismissSuggestion={() => setDiscoveryBaseURLSuggestion(null)}
    />
  )
}
