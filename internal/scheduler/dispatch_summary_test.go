package scheduler

import (
	"encoding/json"
	"math/rand"
	"strings"
	"testing"
	"time"

	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

func TestExplainExhaustionSummarizesBoundedReasons(t *testing.T) {
	now := time.Unix(1000, 0)
	model := "gpt-4o"
	snapshot := &state.ConfigSnapshot{
		Revision: 1,
		GroupCatalog: map[uint]state.GroupCatalogView{
			1: {ID: 1, Name: "disabled", Enabled: false},
			2: {ID: 2, Name: "enabled", Enabled: true},
			3: {ID: 3, Name: "zero-weight", Enabled: true},
			4: {ID: 4, Name: "multi-cred", Enabled: true},
			5: {ID: 5, Name: "empty-cred", Enabled: true},
		},
		Groups: map[uint]state.GroupView{
			1: {ID: 1, Name: "disabled"},
			2: {ID: 2, Name: "enabled"},
			3: {ID: 3, Name: "zero-weight"},
			4: {ID: 4, Name: "multi-cred"},
			5: {ID: 5, Name: "empty-cred"},
		},
		ExecutionCandidates: state.ExecutionCandidateIndex{
			protocol.OpenAICompletions: {
				execution.OperationChatCompletion: {
					model: {
						{GroupID: 1, EntryID: "e1", UpstreamModelID: model, Enabled: true, EntryWeight: 10, Mode: "native"},
						{GroupID: 2, EntryID: "e2", UpstreamModelID: model, Enabled: true, EntryWeight: 10, Mode: "native"},
						{GroupID: 3, EntryID: "e3", UpstreamModelID: model, Enabled: true, EntryWeight: 0, Mode: "native"},
						{GroupID: 4, EntryID: "e4", UpstreamModelID: model, Enabled: true, EntryWeight: 10, Mode: "native"},
						{GroupID: 5, EntryID: "e5", UpstreamModelID: model, Enabled: true, EntryWeight: 10, Mode: "native"},
					},
				},
			},
		},
	}
	iterator := newWithClock(snapshot, staticCredentialSource{
		counts: map[uint]int{2: 1, 4: 2, 5: 0},
		metas:  nil,
	}, Query{
		ClientProtocol: protocol.OpenAICompletions,
		Operation:      execution.OperationChatCompletion,
		ExternalModel:  &model,
		AccessKey:      state.AccessKeyView{ID: 1, Status: state.AccessKeyStatusActive},
	}, rand.New(rand.NewSource(1)), func() time.Time { return now })

	raw := iterator.ExplainExhaustion(now, true)
	if raw == "" {
		t.Fatal("expected non-empty summary")
	}
	if len(raw) > maxDispatchReasonSummaryBytes {
		t.Fatalf("summary too large: %d bytes", len(raw))
	}
	var payload dispatchReasonSummaryPayload
	if err := json.Unmarshal([]byte(raw), &payload); err != nil {
		t.Fatalf("invalid summary json %q: %v", raw, err)
	}
	if !payload.CapacityBlocked {
		t.Fatalf("capacity_blocked = false, want true (%s)", raw)
	}
	want := map[string]int{
		string(ReasonGroupDisabled):         1,
		string(ReasonNoAvailableCredential): 2,
		string(ReasonNoCredentials):         1,
		string(ReasonEntryWeightZero):       1,
	}
	for code, count := range want {
		if payload.Reasons[code] != count {
			t.Fatalf("%s = %d, want %d (%s)", code, payload.Reasons[code], count, raw)
		}
	}
}

func TestExplainExhaustionSeparatesCapacityAndOtherSkipsAndMatchesCheckOrder(t *testing.T) {
	now := time.Unix(1000, 0)
	model := "gpt-4o"
	snapshot := &state.ConfigSnapshot{
		Revision: 1,
		GroupCatalog: map[uint]state.GroupCatalogView{
			1: {ID: 1, Name: "cap", Enabled: true},
			2: {ID: 2, Name: "cfg", Enabled: true},
			3: {ID: 3, Name: "skipped-group-but-no-cred", Enabled: true},
		},
		Groups: map[uint]state.GroupView{
			1: {ID: 1, Name: "cap"},
			2: {ID: 2, Name: "cfg"},
			3: {ID: 3, Name: "skipped-group-but-no-cred"},
		},
		ExecutionCandidates: state.ExecutionCandidateIndex{
			protocol.OpenAICompletions: {
				execution.OperationChatCompletion: {
					model: {
						{GroupID: 1, EntryID: "e1", UpstreamModelID: model, Enabled: true, EntryWeight: 10, Mode: "native"},
						{GroupID: 2, EntryID: "e2", UpstreamModelID: model, Enabled: true, EntryWeight: 10, Mode: "native"},
						{GroupID: 3, EntryID: "e3", UpstreamModelID: model, Enabled: true, EntryWeight: 10, Mode: "native"},
					},
				},
			},
		},
	}
	iterator := newWithClock(snapshot, staticCredentialSource{
		counts: map[uint]int{1: 1, 2: 1, 3: 0},
	}, Query{
		ClientProtocol: protocol.OpenAICompletions,
		Operation:      execution.OperationChatCompletion,
		ExternalModel:  &model,
		AccessKey:      state.AccessKeyView{ID: 1, Status: state.AccessKeyStatusActive},
	}, rand.New(rand.NewSource(1)), func() time.Time { return now })
	iterator.SkipEntryForCapacity(state.RouteEntryKey{GroupID: 1, EntryID: "e1"})
	iterator.SkipEntry(state.RouteEntryKey{GroupID: 2, EntryID: "e2"})
	iterator.SkipGroup(3)

	raw := iterator.ExplainExhaustion(now, false)
	var payload dispatchReasonSummaryPayload
	if err := json.Unmarshal([]byte(raw), &payload); err != nil {
		t.Fatalf("invalid summary json %q: %v", raw, err)
	}
	if payload.Reasons[string(ReasonEntryCapacitySkipped)] != 1 ||
		payload.Reasons[string(ReasonEntrySkipped)] != 1 ||
		payload.Reasons[string(ReasonNoCredentials)] != 1 ||
		payload.Reasons[string(ReasonGroupSkipped)] != 0 {
		t.Fatalf("unexpected reasons: %s", raw)
	}
}

func TestExplainExhaustionNilAndTruncation(t *testing.T) {
	var nilIter *Iterator
	if got := nilIter.ExplainExhaustion(time.Unix(0, 0), false); got != "" {
		t.Fatalf("nil iterator summary = %q, want empty", got)
	}
	if got := encodeDispatchReasonSummary("", false, map[string]int{}); got != "" {
		t.Fatalf("empty summary = %q, want empty", got)
	}
	tooLong := strings.Repeat("x", maxDispatchReasonSummaryBytes+10)
	got := encodeDispatchReasonSummary("", false, map[string]int{
		tooLong:     99,
		"short_key": 1,
	})
	if got != `{"reasons":{"short_key":1}}` {
		t.Fatalf("truncated summary = %q, want shorter key retained", got)
	}
	if got := encodeDispatchReasonSummary("", false, map[string]int{tooLong: 99}); got != "" {
		t.Fatalf("only-overflowing summary = %q, want empty (never {})", got)
	}
}

type staticCredentialSource struct {
	counts map[uint]int
	metas  []state.CredentialMeta
}

func (s staticCredentialSource) CollectCredentialCandidates([]uint, func(uint) bool, time.Time) []state.CredentialMeta {
	return s.metas
}

func (s staticCredentialSource) CredentialCountsByGroup([]uint) map[uint]int {
	return s.counts
}
