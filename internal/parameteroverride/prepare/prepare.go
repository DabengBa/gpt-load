// Package prepare applies group request settings in the same order for each caller.
package prepare

import (
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/parameteroverride"
	"gpt-load/internal/protocol"
	"gpt-load/internal/reasoning"
)

// RequestOptions carries the inputs for one request preparation.
type RequestOptions struct {
	Rules        parameteroverride.Rules
	Client       protocol.Protocol
	Operation    execution.Operation
	Model        string
	Body         []byte
	EntryEffort  string
	ClientEffort string
}

// Request prepares one client-protocol body, preserving configured field ownership.
func Request(options RequestOptions) ([]byte, []string, bool, bool, error) {
	rules := options.Rules
	client := options.Client
	operation := options.Operation
	model := options.Model
	body := options.Body
	body, applied, err := rules.Apply(client, operation, model, body)
	if err != nil {
		return nil, nil, false, false, err
	}
	configured := rules.ConfiguredFields(client, operation, model)
	effort, source, err := reasoning.ResolveEffort(options.EntryEffort, options.ClientEffort)
	if err != nil {
		return nil, nil, false, false, err
	}
	overridden := false
	if dialect.SupportsReasoningEffortOverride(client, operation) && effort != "" && source != reasoning.EffortSourceClient {
		var changed bool
		body, changed, err = dialect.SetReasoningEffort(body, effort, client)
		if err != nil {
			return nil, nil, false, false, err
		}
		applied = applied || changed
		overridden = source == reasoning.EffortSourceEntry
	}
	return body, configured, overridden, applied, nil
}
