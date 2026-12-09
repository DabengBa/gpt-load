package bifrost

import (
	"bytes"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// rewriteInteractionsCreateModel rewrites only an existing top-level model or
// agent field. It never adds, deletes, copies, or rewrites nested fields.
func rewriteInteractionsCreateModel(body []byte, upstreamModel string) ([]byte, error) {
	root := gjson.ParseBytes(body)
	if !root.IsObject() {
		return body, nil
	}
	field := ""
	if root.Get("model").Exists() {
		field = "model"
	} else if root.Get("agent").Exists() {
		field = "agent"
	} else {
		return body, nil
	}
	updated, err := sjson.SetBytesOptions(body, field, upstreamModel, &sjson.Options{Optimistic: true, ReplaceInPlace: true})
	if err != nil {
		return nil, err
	}
	return bytes.TrimSpace(updated), nil
}
