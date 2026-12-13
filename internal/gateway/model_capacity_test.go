package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/gin-gonic/gin"

	"gpt-load/internal/catalog"
	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/health"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
	"gpt-load/internal/testutil/channeltest"
	"gpt-load/internal/testutil/encryptiontest"
)

func capacityPointer(value int64) *int64 { return &value }

func capacityCatalog() *catalog.Snapshot {
	return &catalog.Snapshot{Providers: map[string]catalog.Provider{
		"first": {Models: map[string]catalog.Model{
			"upstream": {Metadata: catalog.ModelMetadata{Limits: catalog.ModelLimits{
				Context: capacityPointer(128000), Input: capacityPointer(100000), Output: capacityPointer(16000),
			}}},
		}},
		"second": {Models: map[string]catalog.Model{
			"other": {Metadata: catalog.ModelMetadata{Limits: catalog.ModelLimits{
				Context: capacityPointer(64000), Output: capacityPointer(8000),
			}}},
		}},
	}}
}

func capacityTarget(group uint, provider, model string) state.RouteTarget {
	return state.RouteTarget{
		GroupID: group, UpstreamModelID: model,
		Enabled:        true,
		ResolvedTarget: channel.ResolvedTarget{CatalogProviderID: provider},
	}
}

func capacitySnapshot(targets ...state.RouteTarget) *state.ConfigSnapshot {
	return &state.ConfigSnapshot{ExecutionCandidates: state.ExecutionCandidateIndex{
		protocol.OpenAICompletions: {execution.OperationChatCompletion: {"alias": targets}},
	}}
}

func decodeCapacityList(t *testing.T, snapshot *state.ConfigSnapshot, key state.AccessKeyView, generation *catalog.Snapshot) openAIModelList {
	t.Helper()
	body, err := buildVisibleModelListWithCatalog(snapshot, key, protocol.OpenAICompletions, 1<<20, generation)
	if err != nil {
		t.Fatal(err)
	}
	var result openAIModelList
	if err := json.Unmarshal(body, &result); err != nil {
		t.Fatal(err)
	}
	return result
}

func TestModelCapacityExactIdentityAndAlias(t *testing.T) {
	snapshot := capacitySnapshot(capacityTarget(1, "first", "upstream"))
	result := decodeCapacityList(t, snapshot, state.AccessKeyView{}, capacityCatalog())
	if len(result.Data) != 1 {
		t.Fatalf("models = %#v", result.Data)
	}
	want := openAIModel{
		ID: "alias", Object: "model", Created: modelPlaceholderUnix, OwnedBy: "gpt-load",
		ContextLength: capacityPointer(128000), MaxInputTokens: capacityPointer(100000), MaxCompletionTokens: capacityPointer(16000),
	}
	if !reflect.DeepEqual(result.Data[0], want) {
		t.Fatalf("model = %#v, want %#v", result.Data[0], want)
	}
	filtered := decodeCapacityList(t, snapshot, state.AccessKeyView{
		Filters: state.FilterSet{Models: map[string]struct{}{"upstream": {}}},
	}, capacityCatalog())
	if len(filtered.Data) != 0 {
		t.Fatalf("model filter did not exclude alias: %#v", filtered)
	}
	generation := capacityCatalog()
	generation.Providers["second"].Models["upstream"] = catalog.Model{
		Metadata: catalog.ModelMetadata{Limits: catalog.ModelLimits{Context: capacityPointer(4096)}},
	}
	got := visibleModelCapacities(capacitySnapshot(capacityTarget(2, "second", "upstream")), state.AccessKeyView{}, "alias", generation)
	if !reflect.DeepEqual(got, catalog.ModelLimits{Context: capacityPointer(4096)}) {
		t.Fatalf("channel-scoped capacities = %#v", got)
	}
	for _, target := range []state.RouteTarget{
		capacityTarget(1, "", "upstream"),
		capacityTarget(1, "missing", "upstream"),
		capacityTarget(1, "first", "alias"),
		capacityTarget(1, "first", ""),
	} {
		got := visibleModelCapacities(capacitySnapshot(target), state.AccessKeyView{}, "alias", capacityCatalog())
		if !reflect.DeepEqual(got, catalog.ModelLimits{}) {
			t.Fatalf("fallback capacities for %#v = %#v", target, got)
		}
	}
}

func TestModelCapacityAllCandidatesAndFilters(t *testing.T) {
	snapshot := capacitySnapshot(capacityTarget(1, "first", "upstream"))
	snapshot.ExecutionCandidates[protocol.OpenAIResponses] = map[execution.Operation]map[string][]state.RouteTarget{
		execution.OperationResponsesCreate: {"alias": {capacityTarget(2, "second", "other")}},
	}
	tests := []struct {
		name    string
		filters state.FilterSet
		want    catalog.ModelLimits
	}{
		{"union minimum and missing input", state.FilterSet{}, catalog.ModelLimits{Context: capacityPointer(64000), Output: capacityPointer(8000)}},
		{"group filters", state.FilterSet{Groups: map[uint]struct{}{1: {}}}, catalog.ModelLimits{Context: capacityPointer(128000), Input: capacityPointer(100000), Output: capacityPointer(16000)}},
		{"protocol filters", state.FilterSet{Protocols: map[protocol.Protocol]struct{}{protocol.OpenAICompletions: {}}}, catalog.ModelLimits{Context: capacityPointer(128000), Input: capacityPointer(100000), Output: capacityPointer(16000)}},
		{"responses only", state.FilterSet{Protocols: map[protocol.Protocol]struct{}{protocol.OpenAIResponses: {}}}, catalog.ModelLimits{Context: capacityPointer(64000), Output: capacityPointer(8000)}},
		{"no group", state.FilterSet{Groups: map[uint]struct{}{99: {}}}, catalog.ModelLimits{}},
		{"unlisted protocol", state.FilterSet{Protocols: map[protocol.Protocol]struct{}{protocol.Anthropic: {}}}, catalog.ModelLimits{}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := visibleModelCapacities(snapshot, state.AccessKeyView{Filters: test.filters}, "alias", capacityCatalog())
			if !reflect.DeepEqual(got, test.want) {
				t.Fatalf("capacities = %#v, want %#v", got, test.want)
			}
		})
	}
}

func TestModelCapacityInvalidValuesAndMissingGeneration(t *testing.T) {
	snapshot := capacitySnapshot(capacityTarget(1, "first", "upstream"))
	generation := capacityCatalog()
	provider := generation.Providers["first"]
	model := provider.Models["upstream"]
	model.Metadata.Limits = catalog.ModelLimits{Context: capacityPointer(0), Input: capacityPointer(-1), Output: capacityPointer(42)}
	provider.Models["upstream"] = model
	got := visibleModelCapacities(snapshot, state.AccessKeyView{}, "alias", generation)
	if !reflect.DeepEqual(got, catalog.ModelLimits{Output: capacityPointer(42)}) {
		t.Fatalf("invalid values retained: %#v", got)
	}
	if got := visibleModelCapacities(snapshot, state.AccessKeyView{}, "alias", nil); !reflect.DeepEqual(got, catalog.ModelLimits{}) {
		t.Fatalf("nil catalog = %#v", got)
	}
	// 未知目标不能被后续已知目标重新填充（遍历顺序不影响结果）。
	for _, targets := range [][]state.RouteTarget{
		{capacityTarget(2, "missing", "x"), capacityTarget(1, "first", "upstream")},
		{capacityTarget(1, "first", "upstream"), capacityTarget(2, "missing", "x")},
	} {
		got := visibleModelCapacities(capacitySnapshot(targets...), state.AccessKeyView{}, "alias", capacityCatalog())
		if !reflect.DeepEqual(got, catalog.ModelLimits{}) {
			t.Fatalf("mixed known/unknown = %#v", got)
		}
	}
}

func TestModelCapacityByteBudgetAndUnchangedProtocols(t *testing.T) {
	snapshot := capacitySnapshot(capacityTarget(1, "first", "upstream"))
	first := capacityCatalog()
	body, err := buildVisibleModelListWithCatalog(snapshot, state.AccessKeyView{}, protocol.OpenAICompletions, 1<<20, first)
	if err != nil {
		t.Fatal(err)
	}
	for _, extra := range []int64{0, 1} {
		got, err := buildVisibleModelListWithCatalog(snapshot, state.AccessKeyView{}, protocol.OpenAICompletions, int64(len(body))+extra, first)
		if err != nil || string(got) != string(body) {
			t.Fatalf("exact budget + %d = %s, %v", extra, got, err)
		}
	}
	if _, err := buildVisibleModelListWithCatalog(snapshot, state.AccessKeyView{}, protocol.OpenAICompletions, int64(len(body))-1, first); err != errModelListTooLarge {
		t.Fatalf("enriched byte budget error = %v", err)
	}
	for _, value := range []protocol.Protocol{protocol.Anthropic, protocol.Gemini, protocol.OpenAIResponses} {
		with, err := buildVisibleModelListWithCatalog(snapshot, state.AccessKeyView{}, value, 1<<20, first)
		if err != nil {
			t.Fatal(err)
		}
		without, err := buildVisibleModelList(snapshot, state.AccessKeyView{}, value, 1<<20)
		if err != nil || string(with) != string(without) {
			t.Fatalf("changed %s list: %s vs %s (%v)", value, with, without, err)
		}
	}
}

func TestModelCapacityLookupAfterVisibilityAndBudget(t *testing.T) {
	snapshot := capacitySnapshot(capacityTarget(1, "first", "upstream"))
	calls := 0
	lookup := func(ids []string) *catalog.Snapshot {
		calls++
		if !reflect.DeepEqual(ids, []string{"alias"}) {
			t.Fatalf("lookup ids = %#v", ids)
		}
		return capacityCatalog()
	}
	if _, err := buildVisibleModelListWithLookup(snapshot, state.AccessKeyView{}, protocol.OpenAICompletions, 0, lookup); err != errModelListTooLarge {
		t.Fatalf("budget error = %v", err)
	}
	key := state.AccessKeyView{Filters: state.FilterSet{Models: map[string]struct{}{"other": {}}}}
	if _, err := buildVisibleModelListWithLookup(snapshot, key, protocol.OpenAICompletions, 1<<20, lookup); err != nil {
		t.Fatal(err)
	}
	if _, err := buildVisibleModelListWithLookup(snapshot, state.AccessKeyView{}, protocol.Anthropic, 1<<20, lookup); err != nil {
		t.Fatal(err)
	}
	if calls != 0 {
		t.Fatalf("unnecessary catalog lookup calls = %d", calls)
	}
	if _, err := buildVisibleModelListWithLookup(snapshot, state.AccessKeyView{}, protocol.OpenAICompletions, 1<<20, lookup); err != nil {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatalf("catalog lookup calls = %d", calls)
	}
}

func TestModelCapacityHTTPReadsPublishedCatalog(t *testing.T) {
	keyService := encryptiontest.Service(t, "capacity-handler-test")
	manager := state.NewManager()
	_, err := manager.Publish(state.CompileInput{
		ChannelRegistry: channeltest.NewRegistry(t),
		Groups: []state.GroupConfig{{
			ID: 1, Name: "test", ChannelID: channel.OpenAI, Params: json.RawMessage(`{}`),
			Models: []state.ModelConfig{{ID: "upstream", Alias: "alias"}}, Enabled: true,
		}},
		AccessKeys: []state.AccessKeyConfig{{
			ID: 1, Name: "client", KeyHash: keyService.Hash("gl-test"), Status: state.AccessKeyStatusActive,
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	runtime := &catalog.Runtime{}
	generation := capacityCatalog()
	generation.Providers["openai"] = generation.Providers["first"]
	runtime.Publish(generation)
	handler := NewHandler(
		channeltest.NewRegistry(t), manager, state.NewCredentialRegistry(),
		&decryptPanicEncryption{Service: keyService}, panicForwarder{}, dialect.NewSet(),
		health.NewStatsStore(), health.NewMutationCoordinator(), nil, nil, nil,
	)
	handler.catalog = runtime
	handler.registry = panicRuntimeRegistry{}
	engine := gin.New()
	bindGatewayRoutesForTest(t, engine, handler)

	request := func() openAIModel {
		t.Helper()
		req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
		req.Header.Set("Authorization", "Bearer gl-test")
		recorder := httptest.NewRecorder()
		engine.ServeHTTP(recorder, req)
		if recorder.Code != http.StatusOK {
			t.Fatalf("response %d: %s", recorder.Code, recorder.Body.String())
		}
		var raw struct {
			Data []map[string]json.RawMessage `json:"data"`
		}
		if err := json.Unmarshal(recorder.Body.Bytes(), &raw); err != nil {
			t.Fatal(err)
		}
		if len(raw.Data) != 1 {
			t.Fatalf("raw list = %#v", raw)
		}
		for _, field := range []string{"context_length", "max_input_tokens", "max_completion_tokens"} {
			if value, ok := raw.Data[0][field]; ok && string(value) == "null" {
				t.Fatalf("%s must be omitted, not null", field)
			}
		}
		var list openAIModelList
		if err := json.Unmarshal(recorder.Body.Bytes(), &list); err != nil {
			t.Fatal(err)
		}
		if len(list.Data) != 1 {
			t.Fatalf("list = %#v", list)
		}
		return list.Data[0]
	}

	first := request()
	if first.ContextLength == nil || *first.ContextLength != 128000 || first.MaxInputTokens == nil || *first.MaxInputTokens != 100000 || first.MaxCompletionTokens == nil || *first.MaxCompletionTokens != 16000 {
		t.Fatalf("initial capacities = %#v", first)
	}
	generation.Providers["openai"].Models["upstream"] = catalog.Model{
		Metadata: catalog.ModelMetadata{Limits: catalog.ModelLimits{Context: capacityPointer(64000)}},
	}
	runtime.Publish(generation)
	second := request()
	if second.ContextLength == nil || *second.ContextLength != 64000 || second.MaxInputTokens != nil || second.MaxCompletionTokens != nil {
		t.Fatalf("updated capacities = %#v", second)
	}
	runtime.Publish(nil)
	third := request()
	if third.ContextLength != nil || third.MaxInputTokens != nil || third.MaxCompletionTokens != nil {
		t.Fatalf("missing catalog = %#v", third)
	}
}
