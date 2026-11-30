package bifrost

import (
	"net/url"
	"strings"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/execution"
)

// probePathHasDuplicateVersion reports only the bounded duplicate version
// layout R4 targets: adjacent identical /v1 path segments. In particular,
// a gateway base URL ending in /v1 followed by a Gemini /v1beta path is not
// a duplicate and is intentionally excluded.
func probePathHasDuplicateVersion(requestURL string) bool {
	path := requestURL
	if parsed, err := url.Parse(requestURL); err == nil && parsed.Path != "" {
		path = parsed.Path
	}
	segments := strings.Split(strings.Trim(path, "/"), "/")
	for i := 0; i+1 < len(segments); i++ {
		if segments[i] == "v1" && segments[i+1] == "v1" {
			return true
		}
	}
	return false
}

// rawNonJSON404Evidence identifies a gateway-style default 404 from the raw
// upstream body before normalization turns SDK errors into synthetic JSON.
// Provider JSON errors (including model_not_found) are excluded so model
// error markers keep priority in the control-plane classifier.
func rawNonJSON404Evidence(status int, body []byte) bool {
	if status != 404 || len(body) == 0 {
		return false
	}
	trimmed := strings.TrimSpace(string(body))
	if trimmed == "" || strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
		return false
	}
	envelope := providerErrorEnvelope(body)
	if envelope.typeValue != "" || envelope.codeValue != "" || envelope.statusValue != "" || envelope.messageValue != "" {
		return false
	}
	lower := strings.ToLower(trimmed)
	for _, marker := range []string{
		"model_not_found", "model not found", "deployment_not_found",
		"unsupported_model", "model unavailable", "model_not_available",
	} {
		if strings.Contains(lower, marker) {
			return false
		}
	}
	return true
}

func rawResponseBytes(raw any) []byte {
	switch value := raw.(type) {
	case string:
		return []byte(value)
	case []byte:
		return value
	default:
		return nil
	}
}

func markProbeRouteEvidence(
	spec execution.AttemptSpec,
	prepared preparedAttempt,
	result *execution.AttemptResult,
) {
	if result == nil || result.Error == nil {
		return
	}
	if spec.Operation != execution.OperationProbe && spec.Operation != execution.OperationModelTrace {
		return
	}
	status := result.StatusCode
	if status == 0 {
		status = result.Error.StatusCode
	}
	if status != 404 {
		return
	}
	requestPath := prepared.typedURL
	if requestPath == "" && prepared.passthrough != nil && prepared.passthrough.UpstreamURL != "" {
		if parsed, err := url.Parse(prepared.passthrough.UpstreamURL); err == nil {
			basePath := strings.TrimRight(parsed.EscapedPath(), "/")
			requestPath = basePath + "/" + strings.TrimLeft(prepared.passthrough.Path, "/")
		}
	}
	if probePathHasDuplicateVersion(requestPath) {
		result.Error.ProbeDuplicateVersionPath = true
	}
}

func markProbeRawResponseEvidence(spec execution.AttemptSpec, result *execution.AttemptResult, raw []byte) {
	if result == nil || result.Error == nil {
		return
	}
	if spec.Operation != execution.OperationProbe && spec.Operation != execution.OperationModelTrace {
		return
	}
	status := result.StatusCode
	if status == 0 {
		status = result.Error.StatusCode
	}
	if rawNonJSON404Evidence(status, raw) {
		result.Error.ProbeRawNonJSON404 = true
	}
}

func markBifrostRawResponseEvidence(
	spec execution.AttemptSpec,
	result *execution.AttemptResult,
	bifrostError *schemas.BifrostError,
) {
	if bifrostError == nil {
		return
	}
	markProbeRawResponseEvidence(spec, result, rawResponseBytes(bifrostError.ExtraFields.RawResponse))
}

func markBifrostRawResponseEvidenceStream(
	spec execution.AttemptSpec,
	result *execution.StreamResult,
	bifrostError *schemas.BifrostError,
) {
	if result == nil || result.Error == nil || bifrostError == nil {
		return
	}
	probeResult := execution.AttemptResult{StatusCode: result.StatusCode, Error: result.Error}
	markProbeRawResponseEvidence(spec, &probeResult, rawResponseBytes(bifrostError.ExtraFields.RawResponse))
}
