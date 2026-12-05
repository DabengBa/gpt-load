package dialect

import (
	"encoding/json"

	"gpt-load/internal/usage"
)

func openAIUsagePatch(root map[string]json.RawMessage, final bool) (usage.Patch, bool) {
	usageObject, diagnostics := usageOptionalObject(root, "usage")
	if usageObject == nil {
		return usage.Patch{Diagnostics: diagnostics}, false
	}
	values, diagnostics := readOpenAIUsageValues(usageObject, diagnostics)
	return assembleOpenAIUsagePatch(values, final, diagnostics), true
}

type openAIUsageValues struct {
	prompt            *int64
	completion        *int64
	total             *int64
	cached            *int64
	cacheWriteUnknown *int64
	thinking          *int64
}

func readOpenAIUsageValues(usageObject map[string]json.RawMessage, diagnostics usage.Diagnostics) (openAIUsageValues, usage.Diagnostics) {
	values := openAIUsageValues{}
	prompt, promptDiagnostics := usageInteger(usageObject, "prompt_tokens", true)
	diagnostics.Merge(promptDiagnostics)
	completion, completionDiagnostics := usageInteger(usageObject, "completion_tokens", true)
	diagnostics.Merge(completionDiagnostics)
	total, totalDiagnostics := usageInteger(usageObject, "total_tokens", false)
	diagnostics.Merge(totalDiagnostics)
	if details, detailDiagnostics := usageOptionalObject(usageObject, "prompt_tokens_details"); details != nil {
		diagnostics.Merge(detailDiagnostics)
		values.cached, detailDiagnostics = usageInteger(details, "cached_tokens", false)
		diagnostics.Merge(detailDiagnostics)
		cacheWrite, cacheWriteDiagnostics := usageInteger(details, "cache_write_tokens", false)
		diagnostics.Merge(cacheWriteDiagnostics)
		if cacheWrite != nil && *cacheWrite > 0 {
			values.cacheWriteUnknown = cacheWrite
			diagnostics.Add(usage.DiagnosticUnsupportedBillableDetail)
		}
		diagnostics.Merge(usageUnsupportedPositiveIntegerDetails(details, "audio_tokens"))
	} else {
		diagnostics.Merge(detailDiagnostics)
	}
	if details, detailDiagnostics := usageOptionalObject(usageObject, "completion_tokens_details"); details != nil {
		diagnostics.Merge(detailDiagnostics)
		thinking, thinkingDiagnostics := usageThinkingInteger(details, "reasoning_tokens")
		diagnostics.Merge(thinkingDiagnostics)
		diagnostics.Merge(usageUnsupportedPositiveIntegerDetails(details, "audio_tokens"))
		if thinking != nil && completion != nil && *thinking > *completion {
			thinking = nil
		}
		values.thinking = thinking
	} else {
		diagnostics.Merge(detailDiagnostics)
	}

	values.prompt = prompt
	values.completion = completion
	values.total = total
	return values, diagnostics
}

func assembleOpenAIUsagePatch(values openAIUsageValues, final bool, diagnostics usage.Diagnostics) usage.Patch {
	prompt := values.prompt
	completion := values.completion
	total := values.total
	cached := values.cached
	cacheWriteUnknown := values.cacheWriteUnknown
	patchThinking := values.thinking
	patch := usage.Patch{Final: final, Diagnostics: diagnostics}
	patch.Thinking = patchThinking
	cacheValue := int64(0)
	if cached != nil {
		cacheValue = *cached
		patch.CacheRead = &cacheValue
	}
	cacheWriteValue := int64(0)
	if cacheWriteUnknown != nil {
		cacheWriteValue = *cacheWriteUnknown
		patch.CacheWriteUnknown = &cacheWriteValue
	}
	if prompt != nil {
		if cached == nil {
			patch.CacheRead = &cacheValue
		}
		uncached := int64(0)
		classifiedInput, classified := usage.CheckedAdd(cacheValue, cacheWriteValue)
		if !classified {
			patch.Diagnostics.Add(usage.DiagnosticInvalidNumber)
			patch.Diagnostics.Add(usage.DiagnosticNegativeValue)
		} else if derived, ok := usage.SubtractCached(*prompt, classifiedInput); ok {
			uncached = derived
		} else {
			patch.Diagnostics.Add(usage.DiagnosticNegativeValue)
		}
		patch.UncachedInput = &uncached
	}
	if completion != nil {
		patch.Output = completion
	}

	tokens := usage.Tokens{}
	if patch.UncachedInput != nil {
		tokens.UncachedInput = *patch.UncachedInput
	}
	if patch.CacheRead != nil {
		tokens.CacheRead = *patch.CacheRead
	}
	if patch.CacheWriteUnknown != nil {
		tokens.CacheWriteUnknown = *patch.CacheWriteUnknown
	}
	if patch.Output != nil {
		tokens.Output = *patch.Output
	}
	usageNormalizedTotal(total, tokens, &patch.Diagnostics)
	return patch
}
