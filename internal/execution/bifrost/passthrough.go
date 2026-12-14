package bifrost

import (
	"bytes"
	"context"
	"encoding/json"
	"mime"
	"net/http"
	"strings"

	"github.com/maximhq/bifrost/core/schemas"

	"gpt-load/internal/channel"
	"gpt-load/internal/execution"
	"gpt-load/internal/execution/geminiembedding"
	"gpt-load/internal/execution/geminiimage"
	"gpt-load/internal/platform/contentcoding"
	"gpt-load/internal/platform/httpheader"
	"gpt-load/internal/protocol"
)

const maxStreamErrorEvidenceBytes = 64 << 10

type passthroughStreamSDKResult struct {
	stream chan *schemas.BifrostStreamChunk
	err    *schemas.BifrostError
}

// nativeMessageProvider 为缺少透传接口的渠道复用相同 wire 协议，保留原有渠道身份。

func (r *Runtime) executePassthrough(
	parent context.Context,
	spec execution.AttemptSpec,
	prepared preparedAttempt,
) execution.AttemptResult {
	if spec.Method == http.MethodHead {
		return r.executeNativeHead(parent, spec, prepared)
	}
	requestContext, requestCancel := boundedRequestContext(parent, spec.Timeouts.Request)
	defer requestCancel()
	callContext, callCancel := context.WithCancel(requestContext)
	defer callCancel()
	preResponse := startPreResponseGate(callCancel, spec.Timeouts)
	defer preResponse.stop()

	bifrostContext := r.newSDKContext(callContext, spec, prepared.directKey)
	cancelCall := func() {
		callCancel()
		bifrostContext.Cancel()
	}
	outcomeChannel := make(chan passthroughStreamSDKResult, 1)
	go func() {
		stream, bifrostError := r.core.PassthroughStream(bifrostContext, prepared.provider, prepared.passthrough)
		outcomeChannel <- passthroughStreamSDKResult{stream: stream, err: bifrostError}
	}()

	var outcome passthroughStreamSDKResult
	select {
	case outcome = <-outcomeChannel:
		if preResponse.expired() || requestContext.Err() != nil {
			return unaryContextFailure(requestContext, preResponse.expired())
		}
	case <-callContext.Done():
		return unaryContextFailure(requestContext, preResponse.expired())
	}
	if outcome.err != nil {
		return unaryErrorResult(outcome.err, bifrostContext, prepared.secrets)
	}
	if outcome.stream == nil {
		return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned no response stream")
	}

	responseObserved := false
	status := 0
	var headers http.Header
	requestID := ""
	var body bytes.Buffer
	var usageEvidence *execution.UsageEvidence
	for {
		select {
		case <-callContext.Done():
			return unaryContextFailure(requestContext, preResponse.expired())
		case chunk, open := <-outcome.stream:
			if !open {
				if !responseObserved {
					return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned an empty response stream")
				}
				goto complete
			}
			if chunk == nil || chunk.BifrostError != nil {
				cancelCall()
				if chunk != nil && chunk.BifrostError != nil {
					return unaryErrorResult(chunk.BifrostError, bifrostContext, prepared.secrets)
				}
				return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned an invalid response chunk")
			}
			response := chunk.BifrostPassthroughResponse
			if response == nil || !validUpstreamStatus(response.StatusCode) {
				cancelCall()
				return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned an invalid response")
			}
			if !responseObserved {
				responseObserved = true
				preResponse.stop()
				status = response.StatusCode
				headers = responseHeaders(response.Headers, bifrostContext, false)
				requestID = upstreamRequestID(headers)
			} else if response.StatusCode != status {
				cancelCall()
				return startedUnaryFailure(status, headers, execution.ErrorKindInternal, "execution runtime changed response status")
			}
			limit := r.unaryResponseBodyLimit(spec)
			if status < http.StatusOK || status >= http.StatusMultipleChoices {
				limit = min(limit, int64(maxStreamErrorEvidenceBytes))
			}
			if int64(len(response.Body)) > limit-int64(body.Len()) {
				cancelCall()
				return startedUnaryFailure(status, headers, execution.ErrorKindInternal, "upstream response exceeds size limit")
			}
			_, _ = body.Write(response.Body)
			if response.PassthroughUsage != nil {
				chunkUsage, err := usageEvidenceFromPassthroughForSpec(spec, response.PassthroughUsage)
				if err != nil {
					cancelCall()
					return startedUnaryFailure(status, headers, execution.ErrorKindInternal, "normalize upstream usage")
				}
				usageEvidence = cloneUsage(chunkUsage)
			}
		}
	}

complete:
	bodyBytes := body.Bytes()
	if spec.ClientProtocol != protocol.OpenAIImages {
		bodyBytes = bytes.Clone(bodyBytes)
	}
	inferredEncoding := contentcoding.Identity
	_, hasEncoding := headers["Content-Encoding"]
	if prepared.mode == channel.RouteNative && !hasEncoding {
		inferredEncoding = sniffUnaryResponseEncoding(bodyBytes)
		if inferredEncoding != contentcoding.Identity {
			headers.Set("Content-Encoding", string(inferredEncoding))
		}
	}
	decodedLimit := r.unaryResponseBodyLimit(spec)
	if inferredEncoding != contentcoding.Identity {
		decodedLimit = min(decodedLimit, execution.UnaryResponseBodyLimit(spec.ClientProtocol))
	}
	if (spec.Operation == execution.OperationProbe || spec.Operation == execution.OperationModelTrace) && spec.ClientProtocol == protocol.OpenAIResponses &&
		prepared.upstreamProtocol == protocol.OpenAIResponses && status >= http.StatusOK &&
		status < http.StatusMultipleChoices {
		encoding, err := contentcoding.ParseContentEncoding(headers.Values("Content-Encoding"))
		var decoded []byte
		if err == nil {
			decoded, err = contentcoding.DecodeLimited(encoding, bodyBytes, decodedLimit)
		}
		if err == nil && isEventStreamContentType(headers.Get("Content-Type")) {
			if !validCompletedResponsesJSON(decoded) {
				decoded, err = normalizeOpenAIResponsesProbeSSE(decoded)
			}
		}
		if err != nil {
			failure := startedUnaryFailure(status, headers, execution.ErrorKindProvider, "upstream returned an invalid protocol probe response")
			failure.Error.OriginHint = execution.ErrorOriginUpstream
			failure.UpstreamProtocol = protocol.OpenAIResponses
			return failure
		}
		bodyBytes = decoded
		httpheader.StripRepresentationMetadata(headers)
		headers.Set("Content-Type", "application/json")
		if usageEvidence == nil {
			usageEvidence = responsesProbeUsage(bodyBytes)
		}
	}
	if spec.Operation == execution.OperationResponsesCreate && spec.ClientProtocol == protocol.OpenAIResponses &&
		prepared.upstreamProtocol == protocol.OpenAIResponses && status >= http.StatusOK && status < http.StatusMultipleChoices &&
		isEventStreamContentType(headers.Get("Content-Type")) {
		encoding, err := contentcoding.ParseContentEncoding(headers.Values("Content-Encoding"))
		if err == nil {
			decoded, decodeErr := contentcoding.DecodeLimited(encoding, bodyBytes, decodedLimit)
			if decodeErr == nil && validCompletedResponsesJSON(decoded) {
				bodyBytes = decoded
				if usageEvidence == nil {
					usageEvidence = responsesProbeUsage(bodyBytes)
				}
				httpheader.StripRepresentationMetadata(headers)
				headers.Set("Content-Type", "application/json")
			}
		}
	}
	var decodedErrorBody []byte
	if encoding := sniffUnaryResponseEncoding(bodyBytes); encoding != contentcoding.Identity {
		if inferredEncoding == contentcoding.Identity || isEventStreamContentType(headers.Get("Content-Type")) {
			return startedUnaryFailure(status, headers, execution.ErrorKindInternal, "encoded upstream response cannot be safely forwarded")
		}
		if status < http.StatusOK || status >= http.StatusMultipleChoices {
			// Classify from plaintext, but keep the wire body for gateway redaction and its wire limit.
			var err error
			decodedErrorBody, err = contentcoding.DecodeLimited(encoding, bodyBytes, min(decodedLimit, execution.DecompressedErrorBodyLimitBytes))
			if err != nil {
				return startedUnaryFailure(status, headers, execution.ErrorKindInternal, "encoded upstream response cannot be safely forwarded")
			}
		} else if decodedLimit < execution.UnaryResponseBodyLimit(spec.ClientProtocol) {
			// The gateway enforces its default decoded limit, not a stricter runtime override.
			if _, err := contentcoding.DecodeLimited(encoding, bodyBytes, decodedLimit); err != nil {
				return startedUnaryFailure(status, headers, execution.ErrorKindInternal, "encoded upstream response cannot be safely forwarded")
			}
		}
	}
	model := openAIResponseModel(bodyBytes, spec.UpstreamModel)
	if status >= http.StatusOK && status < http.StatusMultipleChoices {
		if prepared.mode == channel.RouteConverted && spec.ClientProtocol == protocol.OpenAIImages {
			var err error
			bodyBytes, usageEvidence, err = geminiimage.ConvertResponse(bodyBytes)
			httpheader.StripRepresentationMetadata(headers)
			headers.Set("Content-Type", "application/json")
			if err != nil {
				failure := startedUnaryFailure(http.StatusBadGateway, headers, execution.ErrorKindProvider, geminiimage.ErrInvalidResponse.Error())
				failure.Error.Code = "invalid_image_response"
				failure.Error.StatusCode = http.StatusBadGateway
				failure.Error.Hint = execution.FailureHintRequestRejected
				failure.Error.OriginHint, failure.Error.ScopeHint = execution.ErrorOriginUpstream, execution.ErrorScopeRequest
				return failure
			}
			model = openAIResponseModel(bodyBytes, "")
		}
		if prepared.mode == channel.RouteConverted && spec.ClientProtocol == protocol.OpenAIEmbeddings && prepared.embeddingConversion != nil {
			var err error
			bodyBytes, usageEvidence, err = geminiembedding.ConvertResponse(bodyBytes, *prepared.embeddingConversion)
			httpheader.StripRepresentationMetadata(headers)
			headers.Set("Content-Type", "application/json")
			if err != nil {
				failure := startedUnaryFailure(http.StatusBadGateway, headers, execution.ErrorKindProvider, geminiembedding.ErrInvalidResponse.Error())
				failure.Error.Code = "invalid_embedding_response"
				failure.Error.StatusCode = http.StatusBadGateway
				failure.Error.Hint = execution.FailureHintRequestRejected
				failure.Error.OriginHint, failure.Error.ScopeHint = execution.ErrorOriginUpstream, execution.ErrorScopeRequest
				return failure
			}
			model = openAIResponseModel(bodyBytes, "")
		}
		if needsClientModelAlias(spec) && headers.Get("Content-Encoding") == "" {
			var err error
			bodyBytes, err = rewriteClientResponseModel(spec.ClientProtocol, bodyBytes, spec.ClientModel)
			if err != nil {
				return startedUnaryFailure(status, headers, execution.ErrorKindInternal, "rewrite native response model")
			}
		}
		return execution.AttemptResult{
			DispatchState:     execution.DispatchMaybeSent,
			ResponseStarted:   true,
			StatusCode:        status,
			Header:            headers,
			Body:              bodyBytes,
			Model:             model,
			UpstreamRequestID: requestID,
			Usage:             usageEvidence,
		}
	}
	evidenceBody := decodedErrorBody
	if inferredEncoding == contentcoding.Identity {
		evidenceBody = bodyBytes
		bodyBytes = redactSecrets(bodyBytes, prepared.secrets)
	}
	evidence := passthroughHTTPError(status, headers, evidenceBody, prepared.secrets)
	return execution.AttemptResult{
		DispatchState:     execution.DispatchMaybeSent,
		ResponseStarted:   true,
		StatusCode:        status,
		Header:            headers,
		Body:              bodyBytes,
		Model:             model,
		UpstreamRequestID: requestID,
		Error:             evidence,
	}
}

func isEventStreamContentType(value string) bool {
	mediaType, _, err := mime.ParseMediaType(value)
	return err == nil && strings.EqualFold(mediaType, "text/event-stream")
}

func responsesProbeUsage(responseBody []byte) *execution.UsageEvidence {
	var response struct {
		Usage *schemas.ResponsesResponseUsage `json:"usage"`
	}
	if json.Unmarshal(responseBody, &response) != nil || response.Usage == nil {
		return nil
	}
	usage, err := usageEvidenceFromResponses(response.Usage)
	if err != nil {
		return nil
	}
	return usage
}

func (r *Runtime) executeNativeHead(
	parent context.Context,
	spec execution.AttemptSpec,
	prepared preparedAttempt,
) execution.AttemptResult {
	requestContext, requestCancel := boundedRequestContext(parent, spec.Timeouts.Request)
	defer requestCancel()
	callContext, callCancel := context.WithCancel(requestContext)
	defer callCancel()
	preResponse := startPreResponseGate(callCancel, spec.Timeouts)
	defer preResponse.stop()

	bifrostContext := r.newSDKContext(callContext, spec, prepared.directKey)
	outcomeChannel := make(chan struct {
		response *schemas.BifrostPassthroughResponse
		err      *schemas.BifrostError
	}, 1)
	go func() {
		response, bifrostError := r.core.Passthrough(bifrostContext, prepared.provider, prepared.passthrough)
		outcomeChannel <- struct {
			response *schemas.BifrostPassthroughResponse
			err      *schemas.BifrostError
		}{response: response, err: bifrostError}
	}()

	select {
	case outcome := <-outcomeChannel:
		if preResponse.expired() || requestContext.Err() != nil {
			return unaryContextFailure(requestContext, preResponse.expired())
		}
		preResponse.stop()
		if outcome.err != nil {
			return unaryErrorResult(outcome.err, bifrostContext, prepared.secrets)
		}
		if outcome.response == nil || !validUpstreamStatus(outcome.response.StatusCode) {
			return attemptedUnaryFailure(execution.ErrorKindInternal, "execution runtime returned an invalid response")
		}
		headers := responseHeaders(outcome.response.Headers, bifrostContext, false)
		if len(outcome.response.Body) > 0 {
			return startedUnaryFailure(outcome.response.StatusCode, headers, execution.ErrorKindInternal, "HEAD response contained an unexpected body")
		}
		result := execution.AttemptResult{
			DispatchState:     execution.DispatchMaybeSent,
			ResponseStarted:   true,
			StatusCode:        outcome.response.StatusCode,
			Header:            headers,
			UpstreamRequestID: upstreamRequestID(headers),
		}
		if outcome.response.StatusCode < http.StatusOK || outcome.response.StatusCode >= http.StatusMultipleChoices {
			result.Error = passthroughHTTPError(outcome.response.StatusCode, headers, nil, prepared.secrets)
		}
		return result
	case <-callContext.Done():
		return unaryContextFailure(requestContext, preResponse.expired())
	}
}

func sniffUnaryResponseEncoding(body []byte) contentcoding.Encoding {
	switch {
	case bytes.HasPrefix(body, []byte{0x1f, 0x8b}):
		return contentcoding.Gzip
	case bytes.HasPrefix(body, []byte{0x28, 0xb5, 0x2f, 0xfd}):
		return contentcoding.Zstd
	default:
		return contentcoding.Identity
	}
}

func (r *Runtime) executeNativeStream(
	parent context.Context,
	spec execution.AttemptSpec,
	prepared preparedAttempt,
	sink execution.StreamSink,
) execution.StreamResult {
	requestContext, requestCancel := streamRequestContext(parent, spec.Timeouts.StreamTotal)
	defer requestCancel()
	callContext, callCancel := context.WithCancel(requestContext)
	bifrostContext := r.newStreamingSDKContext(callContext, spec, prepared.directKey)
	cancelCall := func() {
		callCancel()
		bifrostContext.Cancel()
	}
	defer cancelCall()
	preResponse := startPreResponseGate(cancelCall, spec.Timeouts)
	defer preResponse.stop()

	outcomeChannel := make(chan passthroughStreamSDKResult, 1)
	go func() {
		stream, bifrostError := r.core.PassthroughStream(bifrostContext, prepared.provider, prepared.passthrough)
		outcomeChannel <- passthroughStreamSDKResult{stream: stream, err: bifrostError}
	}()

	var outcome passthroughStreamSDKResult
	select {
	case outcome = <-outcomeChannel:
		if preResponse.expired() || requestContext.Err() != nil {
			return streamContextFailure(requestContext, preResponse.expired(), false, nil, "", "", nil)
		}
	case <-callContext.Done():
		return streamContextFailure(requestContext, preResponse.expired(), false, nil, "", "", nil)
	}
	if outcome.err != nil {
		return streamErrorResult(outcome.err, bifrostContext, prepared.secrets, false, 0, nil, "", nil)
	}
	if outcome.stream == nil {
		return attemptedStreamFailure(execution.ErrorKindInternal, "execution runtime returned no stream")
	}

	sequence := uint64(0)
	responseObserved := false
	started := false
	status := 0
	var headers http.Header
	requestID := ""
	model := spec.UpstreamModel
	var usageEvidence *execution.UsageEvidence
	var errorBody bytes.Buffer
	firstEventGate := newNativeFirstSSEEventGate(spec)
	aliasRewriter := newNativeAliasSSERewriter(spec)
	idleTimer := newIdleTimer(spec.Timeouts.StreamIdle)
	defer idleTimer.stop()
	emitReady := func() error {
		if started {
			return nil
		}
		preResponse.stop()
		started = true
		sequence = 1
		return sink(execution.StreamEvent{
			Sequence:          sequence,
			Kind:              execution.StreamEventReady,
			StatusCode:        status,
			Header:            headers.Clone(),
			UpstreamRequestID: requestID,
		})
	}

	for {
		select {
		case <-callContext.Done():
			return nativeStreamContextFailure(requestContext, preResponse.expired(), started, status, headers, requestID, model, usageEvidence)
		case <-requestContext.Done():
			cancelCall()
			return nativeStreamContextFailure(requestContext, false, started, status, headers, requestID, model, usageEvidence)
		case <-idleTimer.channel():
			cancelCall()
			return nativeStreamContextFailure(requestContext, true, started, status, headers, requestID, model, usageEvidence)
		case chunk, open := <-outcome.stream:
			idleTimer.pause()
			if callContext.Err() != nil || requestContext.Err() != nil || preResponse.expired() {
				return nativeStreamContextFailure(requestContext, preResponse.expired(), started, status, headers, requestID, model, usageEvidence)
			}
			if !open {
				if streamDeadlineExceeded(requestContext) {
					return nativeStreamContextFailure(requestContext, false, started, status, headers, requestID, model, usageEvidence)
				}
				if !responseObserved {
					return attemptedStreamFailure(execution.ErrorKindInternal, "execution runtime returned an empty stream")
				}
				if status >= http.StatusOK && status < http.StatusMultipleChoices {
					if err := firstEventGate.finish(); err != nil {
						return attemptedStreamFailure(execution.ErrorKindInternal, "invalid upstream SSE stream")
					}
				}
				if aliasRewriter != nil && status >= http.StatusOK && status < http.StatusMultipleChoices {
					data, err := aliasRewriter.finish()
					if err != nil {
						return streamAliasFailure(status, headers, requestID, model, usageEvidence)
					}
					if len(data) > 0 {
						sequence++
						if err := sink(execution.StreamEvent{Sequence: sequence, Kind: execution.StreamEventData, Data: data}); err != nil {
							return nativeStreamSinkFailure(status, headers, requestID, model, usageEvidence)
						}
					}
				}
				return finishNativeStream(status, headers, requestID, model, usageEvidence, errorBody.Bytes(), prepared.secrets)
			}
			if chunk == nil {
				cancelCall()
				return nativeStreamRuntimeFailure(bifrostContext, prepared.secrets, started, status, headers, model, usageEvidence)
			}
			if chunk.BifrostError != nil {
				cancelCall()
				return streamErrorResult(chunk.BifrostError, bifrostContext, prepared.secrets, started, status, headers, model, usageEvidence)
			}
			response := chunk.BifrostPassthroughResponse
			if response == nil || !validUpstreamStatus(response.StatusCode) {
				cancelCall()
				return nativeStreamRuntimeFailure(bifrostContext, prepared.secrets, started, status, headers, model, usageEvidence)
			}
			if !responseObserved {
				responseObserved = true
				status = response.StatusCode
				headers = responseHeaders(response.Headers, bifrostContext, true)
				// This path validates and emits SSE frames, not an encoded body.
				// Encoding metadata is only retained by the unary collector.
				headers.Del("Content-Encoding")
				requestID = upstreamRequestID(headers)
				if status < http.StatusOK || status >= http.StatusMultipleChoices {
					if err := emitReady(); err != nil {
						callCancel()
						return nativeStreamSinkFailure(status, headers, requestID, model, usageEvidence)
					}
				}
			} else if response.StatusCode != status {
				cancelCall()
				return nativeStreamRuntimeFailure(bifrostContext, prepared.secrets, started, status, headers, model, usageEvidence)
			}

			if len(response.Body) > 0 {
				data := append([]byte(nil), response.Body...)
				if status < http.StatusOK || status >= http.StatusMultipleChoices {
					appendBounded(&errorBody, data, maxStreamErrorEvidenceBytes)
					data = redactSecrets(data, prepared.secrets)
				} else {
					var err error
					data, err = firstEventGate.push(data)
					if err != nil {
						cancelCall()
						if !started {
							return attemptedStreamFailure(execution.ErrorKindInternal, "invalid upstream SSE stream")
						}
						return nativeStreamProtocolFailure(status, headers, requestID, model, usageEvidence)
					}
					if aliasRewriter != nil && len(data) > 0 {
						data, err = aliasRewriter.push(data)
						if err != nil {
							cancelCall()
							if !started {
								return attemptedStreamFailure(execution.ErrorKindInternal, "rewrite client response model")
							}
							return streamAliasFailure(status, headers, requestID, model, usageEvidence)
						}
					}
				}
				if len(data) > 0 {
					if err := emitReady(); err != nil {
						cancelCall()
						return nativeStreamSinkFailure(status, headers, requestID, model, usageEvidence)
					}
					sequence++
					if err := sink(execution.StreamEvent{Sequence: sequence, Kind: execution.StreamEventData, Data: data}); err != nil {
						cancelCall()
						return nativeStreamSinkFailure(status, headers, requestID, model, usageEvidence)
					}
				}
			}
			if response.PassthroughUsage != nil {
				chunkUsage, err := usageEvidenceFromPassthroughForSpec(spec, response.PassthroughUsage)
				if err != nil {
					cancelCall()
					return nativeStreamRuntimeFailure(bifrostContext, prepared.secrets, started, status, headers, model, usageEvidence)
				}
				if chunkUsage != nil {
					usageEvidence = cloneUsage(chunkUsage)
					if !started {
						idleTimer.resume()
						continue
					}
					sequence++
					if err := sink(execution.StreamEvent{
						Sequence: sequence,
						Kind:     execution.StreamEventUsage,
						Usage:    cloneUsage(chunkUsage),
					}); err != nil {
						cancelCall()
						return nativeStreamSinkFailure(status, headers, requestID, model, usageEvidence)
					}
				}
			}
			idleTimer.resume()
		}
	}
}
