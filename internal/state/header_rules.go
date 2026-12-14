package state

import (
	"bytes"
	"strings"
)

// CaptureCredentialHeaders selects names whose configured value expands a key.
func CaptureCredentialHeaders(rules HeaderRules) map[string]bool {
	names := make(map[string]bool)
	for _, entries := range []map[string]string{rules.Set, rules.Default} {
		for name, value := range entries {
			if strings.Contains(value, "${API_KEY}") {
				names[strings.ToLower(name)] = true
			}
		}
	}
	return names
}

// RedactCaptureHeaders works on a copy of serialized headers, not the request.
func RedactCaptureHeaders(data []byte, names map[string]bool) []byte {
	lines := bytes.SplitAfter(data, []byte("\n"))
	sensitive := false
	for i, line := range lines {
		if len(line) > 0 && (line[0] == ' ' || line[0] == '\t') && sensitive {
			lines[i] = nil
			continue
		}
		colon := bytes.IndexByte(line, ':')
		sensitive = colon > 0 && names[strings.ToLower(strings.TrimSpace(string(line[:colon])))]
		if sensitive {
			end := ""
			if bytes.HasSuffix(line, []byte("\r\n")) {
				end = "\r\n"
			} else if bytes.HasSuffix(line, []byte("\n")) {
				end = "\n"
			}
			lines[i] = []byte(string(line[:colon+1]) + " [REDACTED]" + end)
		}
	}
	return bytes.Join(lines, nil)
}
