package bifrost

import (
	"context"
	"fmt"
	"strings"

	"github.com/maximhq/bifrost/core/providers/anthropic"
	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
)

func finishConvertedPreparation(spec execution.AttemptSpec, providerKind channel.ProviderKind, prepared preparedAttempt) (preparedAttempt, *execution.AttemptResult) {
	if spec.RouteMode != execution.RouteConverted ||
		(spec.Operation != execution.OperationChatCompletion && spec.Operation != execution.OperationResponsesCreate) {
		return prepared, nil
	}
	prepared, needsToolHistoryCheck, toolConstraintsValid := prepareConvertedToolConstraints(spec.ClientProtocol, providerKind, spec.UpstreamModel, prepared)
	if !toolConstraintsValid {
		failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, "conversion cannot preserve requested tools or tool choice")
		return preparedAttempt{}, &failure
	}
	vertexChat := providerKind == channel.ProviderGoogleVertex && vertexUsesChatFallback(spec.UpstreamModel)
	if providerKind == channel.ProviderAnthropic || providerKind == channel.ProviderGemini ||
		providerKind == channel.ProviderAWSBedrock || (providerKind == channel.ProviderGoogleVertex && !vertexChat) {
		preserveResponsesGlobalInstructions(prepared.responsesRequest)
	}
	chatFallback := providerKind == channel.ProviderOpenAICompatible || providerKind == channel.ProviderGroq ||
		providerKind == channel.ProviderDeepSeek || vertexChat
	if chatFallback {
		var failure *execution.AttemptResult
		prepared, needsToolHistoryCheck, failure = applyConvertedChatFallback(prepared, providerKind, needsToolHistoryCheck)
		if failure != nil {
			return preparedAttempt{}, failure
		}
	}
	if needsToolHistoryCheck && !convertedTargetPreservesToolHistory(providerKind, spec.UpstreamModel, prepared.responsesRequest) {
		failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, "conversion cannot preserve requested tool history")
		return preparedAttempt{}, &failure
	}
	if chatFallback {
		preserveChatFallbackToolContract(prepared.responsesRequest)
	}
	wantSystems, firstLocation := dialect.MidConversationSystemMessages(spec.ClientProtocol, spec.Body)
	if wantSystems == 0 {
		return prepared, nil
	}
	if !convertedPreservesSystemMessages(spec, providerKind, prepared, wantSystems, vertexChat) {
		detail := firstLocation
		if wantSystems > 1 {
			detail = fmt.Sprintf("%s (first of %d mid-conversation instructions)", firstLocation, wantSystems)
		}
		message := "GPT-Load did not send the request to this target: conversion cannot preserve the instruction at " + detail +
			" in its original position. If the instructions are global, place them before the first turn. If their position matters, use a route that preserves it."
		failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, message)
		failure.Error.ClientMessage = message
		return preparedAttempt{}, &failure
	}
	return prepared, nil
}

func applyConvertedChatFallback(prepared preparedAttempt, providerKind channel.ProviderKind, needsToolHistoryCheck bool) (preparedAttempt, bool, *execution.AttemptResult) {
	dropsTools, newlyAllowed := chatFallbackToolCompatibility(prepared.responsesRequest)
	needsToolHistoryCheck = needsToolHistoryCheck || newlyAllowed
	// Compatible keeps the SDK best-effort conversion behavior; unsupported
	// tools and tool choices may be dropped without rejecting the whole request.
	if dropsTools && providerKind != channel.ProviderOpenAICompatible {
		failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, "Chat conversion cannot preserve requested tools or tool choice")
		return prepared, needsToolHistoryCheck, &failure
	}
	// Responses reasoning.effort serializes to reasoning_effort on Chat
	// Completions. OpenAI-compatible upstreams often treat it as a large token
	// budget, so compatible targets do not forward it.
	if providerKind == channel.ProviderOpenAICompatible {
		dropCompatibleResponsesReasoning(prepared.responsesRequest)
		if failure := flattenCompatibleToolOutputs(prepared.responsesRequest); failure != nil {
			return prepared, needsToolHistoryCheck, failure
		}
	}
	if providerKind == channel.ProviderDeepSeek && deepSeekConversionDisablesThinking(prepared.responsesRequest) {
		failure := notSentConversionFailure(execution.ErrorCodeCriticalSemanticLoss, "DeepSeek conversion cannot preserve explicit thinking with this tool choice or history")
		return prepared, needsToolHistoryCheck, &failure
	}
	return prepared, needsToolHistoryCheck, nil
}

func convertedPreservesSystemMessages(spec execution.AttemptSpec, providerKind channel.ProviderKind, prepared preparedAttempt, wantSystems int, vertexChat bool) bool {
	switch providerKind {
	case channel.ProviderGemini, channel.ProviderAWSBedrock:
		// Existing SDK converters only hoist or rewrite mid-conversation system instructions.
		return false
	case channel.ProviderGoogleVertex:
		// Non-Claude/Gemini Vertex models use the OpenAI wire and keep systems in place.
		return vertexChat
	case channel.ProviderAnthropic:
		// Reuse the SDK ModelCaps and placement rules for this exact request shape.
		ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
		defer ctx.Cancel()
		var request *anthropic.AnthropicMessageRequest
		var err error
		if prepared.request != nil {
			request, err = anthropic.ToAnthropicChatRequest(ctx, prepared.request)
		} else {
			request, err = anthropic.ToAnthropicResponsesRequest(ctx, prepared.responsesRequest)
		}
		keptSystems := 0
		if err == nil && request != nil {
			for _, message := range request.Messages {
				if message.Role == anthropic.AnthropicMessageRoleSystem {
					keptSystems++
				}
			}
		}
		return keptSystems == wantSystems
	default:
		return true
	}
}

func vertexUsesChatFallback(model string) bool {
	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	defer ctx.Cancel()
	return !schemas.IsAnthropicModelFamily(ctx, model) && !schemas.IsGeminiModelFamily(ctx, model) &&
		!schemas.IsGemmaModelFamily(ctx, model) && !schemas.IsAllDigitsASCII(model)
}

func preserveResponsesGlobalInstructions(request *schemas.BifrostResponsesRequest) {
	if request == nil || request.Params == nil || request.Params.Instructions == nil || *request.Params.Instructions == "" {
		return
	}
	// 这些 SDK 转换器优先使用 input 内的 system，可能覆盖并存的 instructions。
	// 将全局指令放在输入前端，让同一转换器按顺序处理，并避免重复发送。
	request.Input = append([]schemas.ResponsesMessage{{
		Type:    schemas.Ptr(schemas.ResponsesMessageTypeMessage),
		Role:    schemas.Ptr(schemas.ResponsesInputMessageRoleSystem),
		Content: &schemas.ResponsesMessageContent{ContentStr: request.Params.Instructions},
	}}, request.Input...)
	request.Params.Instructions = nil
}

func dropCompatibleResponsesReasoning(request *schemas.BifrostResponsesRequest) {
	if request == nil || request.Params == nil {
		return
	}
	request.Params.Reasoning = nil
}

// flattenCompatibleToolOutputs folds array-shaped function_call_output content
// into a single string, or rejects the converted candidate when folding would
// lose content.
//
// The Responses surface allows a tool result to be a list of content blocks,
// and the Responses→Chat conversion carries that list into the chat tool
// message's `content`. Chat Completions types tool content as a string, so
// strict upstreams reject the array with "Input should be a valid string".
// Ordinary input_text/output_text blocks fold into that string joined by
// newline, and an empty array becomes an empty string. Image, file, audio,
// summary, reasoning and unknown blocks have no lossless string spelling, so
// the request is rejected before dispatch instead of degrading the content.
func flattenCompatibleToolOutputs(request *schemas.BifrostResponsesRequest) *execution.AttemptResult {
	if request == nil {
		return nil
	}
	for i := range request.Input {
		item := &request.Input[i]
		if item.Type == nil || *item.Type != schemas.ResponsesMessageTypeFunctionCallOutput {
			continue
		}
		toolMessage := item.ResponsesToolMessage
		if toolMessage == nil || toolMessage.Output == nil {
			continue
		}
		blocks := toolMessage.Output.ResponsesFunctionToolCallOutputBlocks
		if blocks == nil {
			continue
		}
		flattened, ok := flattenToolOutputBlocks(blocks)
		if !ok {
			failure := notSentConversionFailure(
				execution.ErrorCodeCriticalSemanticLoss,
				"Chat conversion cannot preserve tool output content blocks as a string",
			)
			return &failure
		}
		toolMessage.Output.ResponsesToolCallOutputStr = &flattened
		toolMessage.Output.ResponsesFunctionToolCallOutputBlocks = nil
		// The SDK mirrors `output` into Content when it converts, so keep the
		// already-populated mirror from resurrecting the block array.
		if item.Content != nil && len(item.Content.ContentBlocks) > 0 {
			item.Content.ContentBlocks = nil
			if item.Content.ContentStr == nil {
				item.Content.ContentStr = &flattened
			}
		}
	}
	return nil
}

// flattenToolOutputBlocks joins ordinary text blocks with newline and reports
// whether every block survived losslessly.
func flattenToolOutputBlocks(blocks []schemas.ResponsesMessageContentBlock) (string, bool) {
	parts := make([]string, 0, len(blocks))
	for _, block := range blocks {
		isText := (block.Type == schemas.ResponsesInputMessageContentBlockTypeText ||
			block.Type == schemas.ResponsesOutputMessageContentTypeText) && block.Text != nil
		if isText {
			parts = append(parts, *block.Text)
			continue
		}
		return "", false
	}
	return strings.Join(parts, "\n"), true
}

func deepSeekConversionDisablesThinking(request *schemas.BifrostResponsesRequest) bool {
	if request == nil || request.Params == nil || request.Params.Reasoning == nil {
		return false
	}
	reasoning := request.Params.Reasoning
	enabled := (reasoning.Effort != nil && *reasoning.Effort != "" && *reasoning.Effort != "none") ||
		(reasoning.MaxTokens != nil && *reasoning.MaxTokens != 0)
	if !enabled {
		return false
	}
	chat := request.ToChatRequest()
	// 对齐锁定 SDK 的 requiresDeepSeekThinkingDisabled，仅阻断显式开启思考的冲突输入。
	if choice := chat.Params.ToolChoice; choice != nil {
		var kind schemas.ChatToolChoiceType
		if choice.ChatToolChoiceStr != nil {
			kind = schemas.ChatToolChoiceType(*choice.ChatToolChoiceStr)
		} else if choice.ChatToolChoiceStruct != nil {
			kind = choice.ChatToolChoiceStruct.Type
		}
		switch kind {
		case schemas.ChatToolChoiceTypeRequired, schemas.ChatToolChoiceTypeAny, schemas.ChatToolChoiceTypeFunction,
			schemas.ChatToolChoiceTypeCustom, schemas.ChatToolChoiceTypeAllowedTools:
			return true
		}
	}
	for _, message := range chat.Input {
		if message.Role == schemas.ChatMessageRoleAssistant && message.ChatAssistantMessage != nil &&
			len(message.ToolCalls) != 0 && message.Reasoning == nil {
			return true
		}
	}
	return false
}
