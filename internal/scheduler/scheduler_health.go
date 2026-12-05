package scheduler

import (
	"time"
)

// bindings after permanent configuration changes.
func (iterator *Iterator) preferredSelection(now time.Time) (weightedCandidate, bool) {
	if iterator.preferredCredentialID == 0 {
		return weightedCandidate{}, false
	}
	for _, tier := range iterator.tiers {
		for _, pool := range []*candidatePool{&iterator.regular, &iterator.storeDowngraded} {
			for _, modes := range iterator.routeModeTiers {
				weighted, _ := iterator.weightedTierPool(pool, modes, tier, now)
				if selected, found := iterator.preferredCandidate(weighted); found {
					return selected, true
				}
			}
		}
	}
	return weightedCandidate{}, false
}

// preferredCandidate resolves the session-affinity route inside the current
// weighted bucket. The binding pins the credential, exact entry and upstream
// model; the same credential's other models
// stay ordinary candidates.
// snapshot is never forced into scheduling; the gateway owns invalidating
func (iterator *Iterator) preferredCandidate(weighted []weightedCandidate) (weightedCandidate, bool) {
	if iterator == nil || iterator.preferredCredentialID == 0 {
		return weightedCandidate{}, false
	}
	for _, candidate := range weighted {
		if iterator.isPreferredRoute(candidate) {
			return candidate, true
		}
	}
	return weightedCandidate{}, false
}

// isPreferredRoute reports whether the candidate is exactly the remembered
// route: same credential identity, same entry and same upstream model.
// forced back into scheduling. A remembered route that no longer exists in the
func (iterator *Iterator) isPreferredRoute(candidate weightedCandidate) bool {
	if iterator == nil || iterator.preferredCredentialID == 0 || iterator.preferredEntryID == "" ||
		candidate.credential.ID != iterator.preferredCredentialID {
		return false
	}
	return candidate.target.target.EntryID == iterator.preferredEntryID &&
		candidate.target.target.UpstreamModelID == iterator.preferredUpstreamModel
}
