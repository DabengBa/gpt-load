//go:build aix || darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package debugcapture

import (
	"bytes"
	"encoding/json"
	"net/textproto"
	"net/url"
	"regexp"
	"strings"

	"gpt-load/internal/platform/contentcoding"
)

var captureURLSecret = regexp.MustCompile(`(?i)([?&](?:api[_-]?key|x-api-key|x-goog-api-key|key|access_token|token|signature|x-amz-security-token)=)[^&#\s]+`)
var captureQueryParam = regexp.MustCompile(`[?&][^=&#\s]+=[^&#\s]+`)
var captureUserInfo = regexp.MustCompile(`(?i)(https?://)[^/@\s]+@`)
var captureBearer = regexp.MustCompile(`(?i)\b(Bearer|Basic)\s+[^\s,;]+`)
var captureJSONField = regexp.MustCompile(`"(?:\\.|[^"\\])*"\s*:\s*(?:"(?:\\.|[^"\\])*"|[^,}\]\s]+)`)
var captureJSONContainerField = regexp.MustCompile(`"(?:\\.|[^"\\])*"\s*:\s*[\[{]`)

// JSON bodies are held until the full document is available, so credentials
// split across observer callbacks are never persisted in an earlier chunk.
type captureBody struct {
	mode     byte // 0 undecided, 1 passthrough, 2 JSON
	pending  []byte
	encoding contentcoding.Encoding
	encoded  bool
	invalid  bool
}

func (b *captureBody) append(data []byte) []byte {
	if b.encoded {
		if len(b.pending)+len(data) > 8<<20 {
			b.pending = nil
			b.invalid = true
			return nil
		}
		if !b.invalid {
			b.pending = append(b.pending, data...)
		}
		return nil
	}
	if b.mode == 1 {
		return data
	}
	b.pending = append(b.pending, data...)
	if b.mode == 0 {
		trimmed := bytes.TrimLeft(b.pending, " \t\r\n")
		if len(trimmed) == 0 {
			return nil
		}
		if trimmed[0] != '{' && trimmed[0] != '[' {
			b.mode = 1
			result := b.pending
			b.pending = nil
			return result
		}
		b.mode = 2
	}
	if json.Valid(b.pending) {
		result := b.finish()
		b.mode = 0
		return result
	}
	return nil
}

func (b *captureBody) finish() []byte {
	if b.encoded {
		if b.invalid {
			return []byte("[REDACTED]")
		}
		data, err := contentcoding.DecodeLimited(b.encoding, b.pending, 8<<20)
		b.pending = nil
		if err != nil {
			return []byte("[REDACTED]")
		}
		b.encoded = false
		out := b.append(data)
		return append(out, b.finish()...)
	}
	if b.mode != 2 {
		return b.pending
	}

	data := b.pending
	b.pending = nil
	if !json.Valid(data) {
		lower := strings.ToLower(string(data))
		for _, field := range []string{"\\u", "authorization", "api_key", "api-key", "credential", "x-amz-security-token", "proxy_auth", "proxy-key", "access_token", "refresh_token", "client_secret"} {
			if strings.Contains(lower, field) {
				return []byte("[REDACTED]")
			}
		}
		return data
	}
	for _, field := range captureJSONContainerField.FindAll(data, -1) {
		colon := bytes.IndexByte(field, ':')
		var key string
		if json.Unmarshal(bytes.TrimSpace(field[:colon]), &key) == nil && sensitiveCaptureField(key) {
			return []byte("[REDACTED]")
		}
	}
	return captureJSONField.ReplaceAllFunc(data, func(field []byte) []byte {
		colon := bytes.IndexByte(field, ':')
		var key string
		if colon < 0 || json.Unmarshal(bytes.TrimSpace(field[:colon]), &key) != nil || !sensitiveCaptureField(key) {
			return field
		}
		value := bytes.TrimSpace(field[colon+1:])
		var text string
		if json.Unmarshal(value, &text) != nil {
			text = ""
		}
		replacement, _ := json.Marshal(redactCaptureValue(text))
		start := len(field) - len(bytes.TrimLeft(field[colon+1:], " \t\r\n"))
		return append(append([]byte(nil), field[:start]...), replacement...)
	})
}

func captureContentEncoding(data []byte) (contentcoding.Encoding, error) {
	var values []string
	for _, line := range bytes.Split(data, []byte("\n")) {
		name, value, ok := strings.Cut(string(line), ":")
		if ok && strings.EqualFold(textproto.TrimString(name), "Content-Encoding") {
			values = append(values, strings.TrimSpace(value))
		}
	}
	return contentcoding.ParseContentEncoding(values)
}

func sensitiveCaptureField(name string) bool {
	switch strings.ToLower(strings.ReplaceAll(name, "_", "-")) {
	case "authorization", "proxy-authorization", "proxy-auth", "x-api-key", "x-goog-api-key", "api-key", "x-amz-security-token", "credential", "proxy-key", "access-key", "client-secret", "access-token", "refresh-token", "id-token":
		return true
	}
	return false
}

func redactCaptureValue(value string) string {
	fields := strings.Fields(value)
	if len(fields) > 1 && (strings.EqualFold(fields[0], "bearer") || strings.EqualFold(fields[0], "basic") || strings.EqualFold(fields[0], "token")) {
		return fields[0] + " [REDACTED]"
	}
	return "[REDACTED]"
}

func redactCaptureText(value string) string {
	value = redactCaptureURLs(value)
	return captureBearer.ReplaceAllString(value, `${1} [REDACTED]`)
}

func redactCaptureURLs(value string) string {
	value = captureURLSecret.ReplaceAllString(value, `${1}[REDACTED]`)
	value = captureQueryParam.ReplaceAllStringFunc(value, func(param string) string {
		equal := strings.IndexByte(param, '=')
		key, err := url.QueryUnescape(param[1:equal])
		if err != nil {
			return param[:equal+1] + "[REDACTED]"
		}
		switch strings.ToLower(key) {
		case "key", "token", "access_token", "signature":
			return param[:equal+1] + "[REDACTED]"
		}
		if sensitiveCaptureField(key) {
			return param[:equal+1] + "[REDACTED]"
		}
		return param
	})
	return captureUserInfo.ReplaceAllString(value, `${1}[REDACTED]@`)
}

func redactCaptureJSON(value any) any {
	switch v := value.(type) {
	case map[string]any:
		for key, item := range v {
			if sensitiveCaptureField(key) {
				switch text := item.(type) {
				case string:
					v[key] = redactCaptureValue(text)
				case []any:
					for i, entry := range text {
						if s, ok := entry.(string); ok {
							text[i] = redactCaptureValue(s)
						} else {
							text[i] = "[REDACTED]"
						}
					}
				default:
					v[key] = "[REDACTED]"
				}
			} else {
				v[key] = redactCaptureJSON(item)
			}
		}
	case []any:
		for i, item := range v {
			v[i] = redactCaptureJSON(item)
		}
	case string:
		return redactCaptureText(v)
	}
	return value
}

func redactCaptureMetadata(data []byte) ([]byte, error) {
	var value any
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if err := decoder.Decode(&value); err != nil {
		return nil, err
	}
	return json.Marshal(redactCaptureJSON(value))
}

func redactCaptureHeaders(data []byte) []byte {
	lines := bytes.SplitAfter(data, []byte("\n"))
	sensitive := false
	for i, line := range lines {
		if len(line) > 0 && (line[0] == ' ' || line[0] == '\t') && sensitive {
			lines[i] = nil
			continue
		}
		colon := bytes.IndexByte(line, ':')
		if colon < 0 {
			fields := strings.Fields(string(line))
			if len(fields) > 0 && sensitiveCaptureField(fields[0]) {
				lines[i] = []byte(fields[0] + ": [REDACTED]\r\n")
				sensitive = true
				continue
			}
		}
		sensitive = colon > 0 && sensitiveCaptureField(string(line[:colon]))
		if !sensitive {
			lines[i] = []byte(redactCaptureURLs(string(line)))
			continue
		}
		end := ""
		if bytes.HasSuffix(line, []byte("\r\n")) {
			end = "\r\n"
		} else if bytes.HasSuffix(line, []byte("\n")) {
			end = "\n"
		}
		value := strings.TrimSpace(string(line[colon+1:]))
		lines[i] = []byte(string(line[:colon+1]) + " " + redactCaptureValue(value) + end)
	}
	return bytes.Join(lines, nil)
}
