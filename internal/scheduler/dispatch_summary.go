package scheduler

import (
	"encoding/json"
	"sort"
	"time"

	"gpt-load/internal/state"
)

const (
	ReasonEntryCapacitySkipped ReasonCode = "entry_capacity_skipped"
	ReasonEntrySkipped         ReasonCode = "entry_skipped"
	ReasonGroupSkipped         ReasonCode = "group_skipped"
	ReasonAlreadyTried         ReasonCode = "already_tried"

	maxDispatchReasonSummaryBytes = 512
)

type dispatchReasonSummaryPayload struct {
	Static          string         `json:"static,omitempty"`
	CapacityBlocked bool           `json:"capacity_blocked,omitempty"`
	Reasons         map[string]int `json:"reasons,omitempty"`
}

type summaryTarget struct {
	groupID         uint
	entryID         string
	upstreamModelID string
}

// ExplainExhaustion summarizes why the request's already-scoped route targets
// could not supply a candidate. It avoids copying full GroupView structs and
// stays inside this iterator's route pools.
func (iterator *Iterator) ExplainExhaustion(now time.Time, capacityBlocked bool) string {
	if iterator == nil {
		return ""
	}
	reasons := make(map[string]int, len(iterator.excludedStaticReasons)+4)
	for code, count := range iterator.excludedStaticReasons {
		if code != "" && count > 0 {
			reasons[string(code)] += count
		}
	}
	iterator.collectPoolExclusionReasons(now, reasons)
	staticCode := string(iterator.staticReason)
	if staticCode == "" && !capacityBlocked && len(reasons) == 0 {
		return ""
	}
	return encodeDispatchReasonSummary(staticCode, capacityBlocked, reasons)
}

func (iterator *Iterator) collectPoolExclusionReasons(now time.Time, reasons map[string]int) {
	if iterator.credentials == nil {
		return
	}
	targets, groupIDs := iterator.summaryTargets()
	if len(targets) == 0 {
		return
	}
	configuredCounts := iterator.credentials.CredentialCountsByGroup(groupIDs)
	collected := iterator.credentials.CollectCredentialCandidates(groupIDs, nil, now)
	credentialsByGroup := make(map[uint][]state.CredentialMeta, len(collected))
	for _, credential := range collected {
		credentialsByGroup[credential.GroupID] = append(credentialsByGroup[credential.GroupID], credential)
	}
	entryRuntime, hasEntryRuntime := iterator.credentials.(state.EntryRuntimeSource)
	// Keep the exact check order of weightedTierPool so exclusion attribution
	// matches runtime selection.
	for _, target := range targets {
		groupID := target.groupID
		entryKey := state.RouteEntryKey{GroupID: groupID, EntryID: target.entryID}
		if _, skipped := iterator.skippedEntries[entryKey]; skipped {
			if _, forCapacity := iterator.capacitySkippedEntries[entryKey]; forCapacity {
				reasons[string(ReasonEntryCapacitySkipped)]++
			} else {
				reasons[string(ReasonEntrySkipped)]++
			}
			continue
		}
		if configuredCounts[groupID] == 0 {
			reasons[string(ReasonNoCredentials)]++
			continue
		}
		if configuredCounts[groupID] > 1 {
			reasons[string(ReasonNoAvailableCredential)]++
			continue
		}
		groupCredentials := credentialsByGroup[groupID]
		if len(groupCredentials) != 1 {
			reasons[string(ReasonNoAvailableCredential)]++
			continue
		}
		credential := groupCredentials[0]
		if hasEntryRuntime {
			entryState, _ := entryRuntime.EntryRuntime(entryKey, now)
			if entryState.RuntimeState(now) != state.EntryRuntimeAvailable {
				if entryState.Blacklisted {
					reasons[string(ReasonEntryBlacklisted)]++
				} else {
					reasons[string(ReasonEntryCooldown)]++
				}
				continue
			}
		}
		if iterator.allowedCredentialIDs != nil {
			if _, allowed := iterator.allowedCredentialIDs[credential.ID]; !allowed {
				reasons[string(ReasonCredentialNotAllowed)]++
				continue
			}
		}
		if _, skipped := iterator.skippedGroups[groupID]; skipped {
			reasons[string(ReasonGroupSkipped)]++
			continue
		}
		key := candidateKey{credentialID: credential.ID, upstreamModel: target.upstreamModelID}
		if _, tried := iterator.tried[key]; tried {
			reasons[string(ReasonAlreadyTried)]++
		}
	}
}

func (iterator *Iterator) summaryTargets() ([]summaryTarget, []uint) {
	totalTargets := 0
	for _, pool := range []*candidatePool{&iterator.regular, &iterator.storeDowngraded} {
		for _, byTier := range pool.tierTargetsByMode {
			for _, tierTargets := range byTier {
				totalTargets += len(tierTargets)
			}
		}
	}
	if totalTargets == 0 {
		return nil, nil
	}
	targets := make([]summaryTarget, 0, totalTargets)
	groupIDs := make([]uint, 0)
	seenGroups := make(map[uint]struct{})
	for _, pool := range []*candidatePool{&iterator.regular, &iterator.storeDowngraded} {
		for _, byTier := range pool.tierTargetsByMode {
			for _, tierTargets := range byTier {
				for _, target := range tierTargets {
					groupID := target.target.GroupID
					targets = append(targets, summaryTarget{
						groupID:         groupID,
						entryID:         target.target.EntryID,
						upstreamModelID: target.target.UpstreamModelID,
					})
					if _, dup := seenGroups[groupID]; dup {
						continue
					}
					seenGroups[groupID] = struct{}{}
					groupIDs = append(groupIDs, groupID)
				}
			}
		}
	}
	return targets, groupIDs
}

func encodeDispatchReasonSummary(staticCode string, capacityBlocked bool, reasons map[string]int) string {
	if staticCode == "" && !capacityBlocked && len(reasons) == 0 {
		return ""
	}
	payload := dispatchReasonSummaryPayload{
		Static:          staticCode,
		CapacityBlocked: capacityBlocked,
		Reasons:         reasons,
	}
	raw, err := json.Marshal(payload)
	if err == nil && len(raw) <= maxDispatchReasonSummaryBytes {
		return string(raw)
	}
	// Deterministic truncation if an unexpectedly large reason map appears:
	// keep highest-count codes first, breaking ties alphabetically, and skip
	// entries that overflow so shorter codes may still fit.
	type entry struct {
		code  string
		count int
	}
	entries := make([]entry, 0, len(reasons))
	for code, count := range reasons {
		entries = append(entries, entry{code: code, count: count})
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].count != entries[j].count {
			return entries[i].count > entries[j].count
		}
		return entries[i].code < entries[j].code
	})
	trimmed := make(map[string]int, len(entries))
	for _, item := range entries {
		trimmed[item.code] = item.count
		candidate, marshalErr := json.Marshal(dispatchReasonSummaryPayload{
			Static:          staticCode,
			CapacityBlocked: capacityBlocked,
			Reasons:         trimmed,
		})
		if marshalErr != nil || len(candidate) > maxDispatchReasonSummaryBytes {
			delete(trimmed, item.code)
			continue
		}
	}
	if staticCode == "" && !capacityBlocked && len(trimmed) == 0 {
		return ""
	}
	raw, err = json.Marshal(dispatchReasonSummaryPayload{
		Static:          staticCode,
		CapacityBlocked: capacityBlocked,
		Reasons:         trimmed,
	})
	if err != nil || len(raw) > maxDispatchReasonSummaryBytes {
		if staticCode == "" && !capacityBlocked {
			return ""
		}
		fallback, fallbackErr := json.Marshal(dispatchReasonSummaryPayload{
			Static:          staticCode,
			CapacityBlocked: capacityBlocked,
		})
		if fallbackErr != nil || len(fallback) > maxDispatchReasonSummaryBytes {
			return ""
		}
		return string(fallback)
	}
	return string(raw)
}
