package dialect

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode"
)

func inspectPromptCacheKey(body []byte) string {
	decoder := json.NewDecoder(bytes.NewReader(body))
	root, err := decoder.Token()
	if err != nil || root != json.Delim('{') {
		return ""
	}
	seen := false
	var result string
	for decoder.More() {
		field, err := decoder.Token()
		if err != nil {
			return ""
		}
		var value json.RawMessage
		if err := decoder.Decode(&value); err != nil {
			return ""
		}
		if field != "prompt_cache_key" {
			continue
		}
		if seen {
			return ""
		}
		seen = true
		if json.Unmarshal(value, &result) != nil || !validPromptCacheKey(result) {
			return ""
		}
	}
	return result
}

// maxPromptCacheKeyBytes 限定单个显式 prompt 缓存键信号的长度。
const maxPromptCacheKeyBytes = 256

// validPromptCacheKey 接受一个可选的显式亲和信号。无效或
// 超长提示会被忽略而不是拒绝，从而不会阻断请求。
func validPromptCacheKey(value string) bool {
	return value != "" &&
		len(value) <= maxPromptCacheKeyBytes &&
		strings.TrimSpace(value) == value &&
		!strings.ContainsFunc(value, unicode.IsControl)
}
