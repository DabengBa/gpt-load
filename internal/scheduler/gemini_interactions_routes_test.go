package scheduler

import (
	"encoding/json"
	"testing"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
	"gpt-load/internal/testutil/channeltest"
)

func TestGeminiInteractionsConvertedResponsesRoutes(t *testing.T) {
	snapshot, err := state.Compile(state.CompileInput{ChannelRegistry: channeltest.NewRegistry(t), Groups: []state.GroupConfig{{ID: 1, Name: "interactions", ChannelID: channel.GeminiInteractions, Params: json.RawMessage(`{}`), Enabled: true, Models: []state.ModelConfig{{ID: "gemini-2.5-flash", Alias: "public", Weight: intPointer(100)}}}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name  string
		op    execution.Operation
		model *string
		store execution.ResponsesStorePreference
		want  bool
	}{
		{"stored create", execution.OperationResponsesCreate, modelPointer("public"), execution.ResponsesStorePreferenceRequireStored, true},
		{"retrieve", execution.OperationResponsesRetrieve, nil, "", true},
		{"cancel", execution.OperationResponsesCancel, nil, "", true},
		{"delete", execution.OperationResponsesDelete, nil, "", true},
		{"input items absent", execution.OperationResponsesInputItems, nil, "", false},
		{"other native create semantics", execution.OperationResponsesCreate, modelPointer("public"), "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := Inspect(snapshot, []state.CredentialRuntimeView{{ID: 11, GroupID: 1}}, Query{ClientProtocol: protocol.OpenAIResponses, Operation: tc.op, ExternalModel: tc.model, RouteRequirement: execution.RouteRequirementNative, ResponsesStorePreference: tc.store}, inspectNow())
			if err != nil {
				t.Fatal(err)
			}
			if got.Routable != tc.want {
				t.Fatalf("inspection = %#v, want routable %v", got, tc.want)
			}
		})
	}
}
