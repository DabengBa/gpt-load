package gateway

import (
	"encoding/json"
	"gpt-load/internal/metrics"
	"math"

	"github.com/maximhq/bifrost/core/schemas"
	"gpt-load/internal/accessquota"
	"gpt-load/internal/pricing"
	"gpt-load/internal/usage"
)

// estimateAttemptReservation prices the effective post-conversion request once
// using its frozen attempt pricing. It fails closed as unavailable when the
// price table or required rates are unknown; callers keep the existing
// unpriced admission path in that case.
func estimateAttemptReservation(frozen frozenAttemptPricing, body []byte, outputBudget int64) int64 {
	if !frozen.applicable || !frozen.metadataSet || frozen.table == nil || frozen.upstreamModel == "" || outputBudget <= 0 {
		return 0
	}
	inputTokens, outputTokens := reservationTokens(body, frozen.channelID, frozen.upstreamModel, outputBudget)
	result := usage.Result{
		State: usage.StateComplete,
		Tokens: usage.Tokens{
			UncachedInput: inputTokens,
			Output:        outputTokens,
		},
	}
	quote := frozen.table.QuoteForMode(
		pricing.Identity{ChannelID: frozen.channelID, ModelID: frozen.upstreamModel},
		result,
		frozen.pricingMode,
	)
	if quote.State != pricing.CostStatePriced || quote.EstimatedCostNanoUSD <= 0 {
		return 0
	}
	return int64(quote.EstimatedCostNanoUSD)
}

func reservationTokens(body []byte, channelID, model string, outputBudget int64) (inputTokens, outputTokens int64) {
	effective := body
	if len(body) == 0 {
		effective = []byte(`{}`)
	}
	var fields struct {
		Input               json.RawMessage `json:"input"`
		Messages            json.RawMessage `json:"messages"`
		MaxTokens           *int64          `json:"max_tokens"`
		MaxCompletionTokens *int64          `json:"max_completion_tokens"`
		MaxOutputTokens     *int64          `json:"max_output_tokens"`
		GenerationSnake     json.RawMessage `json:"generation_config"`
		GenerationConfig    json.RawMessage `json:"generationConfig"`
	}
	_ = json.Unmarshal(effective, &fields)
	inputTokens = reservationInputTokens(effective, fields.Input, fields.Messages)
	outputLimit := int64(0)
	for _, limit := range []*int64{fields.MaxCompletionTokens, fields.MaxTokens, fields.MaxOutputTokens} {
		if limit != nil && *limit > 0 {
			outputLimit = *limit
			break
		}
	}
	if len(fields.GenerationConfig) == 0 {
		fields.GenerationConfig = fields.GenerationSnake
	}
	if len(fields.GenerationConfig) > 0 {
		var generation struct {
			MaxOutputTokens *int64 `json:"maxOutputTokens"`
			Snake           *int64 `json:"max_output_tokens"`
		}
		_ = json.Unmarshal(fields.GenerationConfig, &generation)
		if generation.MaxOutputTokens == nil {
			generation.MaxOutputTokens = generation.Snake
		}
		if generation.MaxOutputTokens != nil && *generation.MaxOutputTokens > 0 {
			outputLimit = *generation.MaxOutputTokens
		}
	}
	outputTokens = outputBudget
	if outputLimit > 0 && outputLimit < outputTokens {
		outputTokens = outputLimit
	}
	if cap := int64(schemas.ResolveModelCaps(reservationProvider(channelID), model).MaxOutputTokens(0)); cap > 0 && cap < outputTokens {
		outputTokens = cap
	}
	return inputTokens, outputTokens
}

func reservationInputTokens(body, input, messages json.RawMessage) int64 {
	// This estimate never changes the upstream generation limit.
	const bytesPerToken = 4
	size := len(body)
	if len(messages) > 0 {
		var parts []struct {
			Content json.RawMessage `json:"content"`
		}
		if json.Unmarshal(messages, &parts) == nil {
			contentSize := 0
			for _, part := range parts {
				var text string
				if json.Unmarshal(part.Content, &text) == nil {
					contentSize += len(text)
					continue
				}
				contentSize += len(part.Content)
			}
			if contentSize > 0 {
				size = contentSize
			}
		}
	} else if len(input) > 0 {
		var text string
		if json.Unmarshal(input, &text) == nil {
			size = len(text)
		} else {
			size = len(input)
		}
	}
	tokens := int64(size) / bytesPerToken
	if tokens > math.MaxInt64/2 {
		return math.MaxInt64 / 2
	}
	return tokens
}

func reservationProvider(channelID string) schemas.ModelProvider {
	switch channelID {
	case "anthropic":
		return schemas.Anthropic
	case "gemini", "gemini-openai-compatibility", "gemini-interactions":
		return schemas.Gemini
	case "openai-compatible":
		return schemas.OpenAI
	default:
		return schemas.OpenAI
	}
}

func (handler *Handler) reserveAttemptBudget(a *requestAccessQuotaAdmission, frozen frozenAttemptPricing, body []byte, recorder *requestRecorder) (accessquota.Decision, bool) {
	if a == nil || handler.accessQuota == nil {
		return accessquota.Decision{Allowed: true}, true
	}
	estimate := estimateAttemptReservation(frozen, body, handler.reserveOutputTokens)
	known := int64(0)
	if recorder != nil {
		known = recorder.estimatedCostNanoUSD()
	}
	target, ok := addReservationTarget(known, estimate)
	if !ok {
		return accessquota.Decision{}, true
	}
	var d accessquota.Decision
	current := true
	now := handler.quotaNow()
	if a.admitted {
		d = handler.accessQuota.Adjust(a.ticket, now, target)
	} else if a.snapshot != nil {
		a.ticket, d, current = handler.admitAccessQuotaReservedForSnapshot(a.snapshot, a.accessKeyID, now, a.concurrencyLimit, target)
	} else {
		a.ticket, d = handler.accessQuota.AdmitReserved(a.accessKeyID, now, a.concurrencyLimit, target)
	}
	if current && !d.Allowed {
		if d.ConcurrencyLimited {
			metrics.IncQuotaRejection("concurrency")
		} else {
			metrics.IncQuotaRejection("budget")
		}
	}
	if d.Allowed {
		if estimate == 0 && frozen.applicable {
			metrics.IncQuotaEstimateUnavailable()
		}
		a.admitted = true
		a.reservedNanoUSD = target
		a.estimateAvailable = estimate > 0
	}
	return d, current
}

func (handler *Handler) settleQuota(a *requestAccessQuotaAdmission, recorder *requestRecorder) {
	if a == nil || !a.admitted {
		return
	}
	a.admitted = false
	var cost int64
	defer func() {
		handler.logAccessQuotaCompletionFault(a.accessKeyID, handler.accessQuota.Complete(a.ticket, cost))
	}()
	cost = recorder.estimatedCostNanoUSD()
}

func addReservationTarget(knownCost, estimate int64) (int64, bool) {
	if knownCost < 0 || estimate < 0 || knownCost > math.MaxInt64-estimate {
		return 0, false
	}
	return knownCost + estimate, true
}
