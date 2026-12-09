package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync/atomic"
	"time"

	"gpt-load/internal/codexrecovery"
	"gpt-load/internal/dialect"
	"gpt-load/internal/execution"
	"gpt-load/internal/execution/responsealias"
	"gpt-load/internal/protocol"
	"gpt-load/internal/scheduler"
	"gpt-load/internal/state"
)

type websocketAttemptOptions struct {
	cancel                                   context.CancelFunc
	binding                                  *websocketBinding
	lane                                     string
	selection                                scheduler.Selection
	ref                                      state.CredentialRef
	input                                    ForwardInput
	body                                     []byte
	recorder                                 *requestRecorder
	unlock                                   func()
	firstByteDeadline                        time.Time
	bufferFirstError, bufferRecoverableError bool
}

type websocketAttemptEvent struct {
	Type       string          `json:"type"`
	StreamID   json.RawMessage `json:"stream_id"`
	ResponseID string          `json:"response_id"`
	Response   json.RawMessage `json:"response"`
}
type websocketAttemptResponse struct {
	ID     string `json:"id"`
	Object string `json:"object"`
	Model  string `json:"model"`
	Status string `json:"status"`
}
type websocketAttempt struct {
	websocketAttemptOptions
	s                    *websocketConnection
	observer             *streamEventObserver
	result               UpstreamResult
	responseID           string
	timedOut             atomic.Bool
	first, idle          *streamWatchdog
	onResponse           func([]byte) error
	eventProtocolFailure bool
}

func (s *websocketConnection) runWebsocketAttempt(ctx context.Context, options websocketAttemptOptions) UpstreamResult {
	a := &websocketAttempt{websocketAttemptOptions: options, s: s, result: UpstreamResult{UpstreamProtocol: protocol.OpenAIResponses}}
	a.observer = newStreamEventObserver(options.input.Dialect, newUsageCaptureBoundary().newStreamForRequest(options.input.Dialect, options.input.ObserveUsage))
	a.first = newStreamWatchdog(websocketCancelCloser{options.cancel, &a.timedOut}, time.Until(options.firstByteDeadline))
	if !options.firstByteDeadline.IsZero() {
		if time.Until(options.firstByteDeadline) <= 0 {
			a.first.interrupt(errStreamIdleTimeout)
		} else {
			a.first.reset()
		}
	}
	defer a.first.stop()
	defer func() {
		if a.idle != nil {
			a.idle.stop()
		}
	}()
	a.onResponse = s.handler.responseBindingObserver(s.keyID, options.selection, options.ref, options.input.Request, options.input.ExternalModel, false)
	wsResult := options.binding.session.ExecuteTurn(ctx, options.body, a.handleEvent)
	options.input.providerFeedback.complete()
	a.first.stop()
	if a.idle != nil {
		a.idle.stop()
	}
	a.finalize(ctx, wsResult)
	return a.result
}
func (a *websocketAttempt) handleEvent(ctx context.Context, body []byte) (eventErr error) {
	defer func() {
		if errors.Is(eventErr, ErrUpstreamProtocol) {
			a.eventProtocolFailure = true
		}
	}()
	event, response, err := a.parseEvent(body)
	if err != nil {
		return err
	}
	observation, providerError, err := a.classifyEvent(body, event, response)
	if err != nil {
		return err
	}
	return a.emitEvent(ctx, body, event, response, observation, providerError)
}
func (a *websocketAttempt) parseEvent(body []byte) (websocketAttemptEvent, websocketAttemptResponse, error) {
	var response websocketAttemptResponse
	var event websocketAttemptEvent
	if len(body) > a.s.handler.websocketLimits.message || json.Unmarshal(body, &event) != nil || a.observer.sawTerminal {
		return event, response, ErrUpstreamProtocol
	}
	var eventLane string
	if len(event.StreamID) > 0 && (json.Unmarshal(event.StreamID, &eventLane) != nil || !validWebsocketLane(eventLane)) {
		return event, response, ErrUpstreamProtocol
	}
	if eventLane != a.lane {
		return event, response, ErrUpstreamProtocol
	}
	if a.input.providerFeedback != nil {
		a.input.providerFeedback.observeProviderPayload()
	}
	if len(event.Response) > 0 && json.Unmarshal(event.Response, &response) != nil {
		return event, response, ErrUpstreamProtocol
	}
	id := response.ID
	if id == "" {
		id = event.ResponseID
	}
	if len(id) > 4096 || (a.responseID != "" && id != "" && a.responseID != id) ||
		(response.ID != "" && event.ResponseID != "" && response.ID != event.ResponseID) {
		return event, response, ErrUpstreamProtocol
	}
	if id != "" {
		a.responseID = id
	}
	if event.Type == "response.completed" || (event.Type == "response.done" && response.Status == "completed") {
		if response.ID == "" || response.Object != "response" || (response.Status != "" && response.Status != "completed") {
			return event, response, ErrUpstreamProtocol
		}
	}

	return event, response, nil
}
func (a *websocketAttempt) classifyEvent(body []byte, event websocketAttemptEvent, response websocketAttemptResponse) (dialect.StreamEvent, bool, error) {
	a.first.stop()
	if a.idle == nil {
		a.idle = newStreamWatchdog(websocketCancelCloser{a.cancel, &a.timedOut}, a.selection.Group.Timeouts.StreamIdle)
	}
	if a.selection.Group.Timeouts.StreamIdle > 0 {
		a.idle.reset()
	}
	observation := dialect.StreamEvent{Name: event.Type, Payload: body}
	if event.Type == "response.done" {
		// done 按真实 status 进入既有 usage/终态解析；下游仍收到原始事件。
		observation.Name = "response.failed"
		if response.Status == "completed" {
			observation.Name = "response.completed"
		}
		if response.Status == "incomplete" {
			observation.Name = "response.incomplete"
		}
		var fields map[string]json.RawMessage
		if json.Unmarshal(body, &fields) != nil {
			return observation, false, ErrUpstreamProtocol
		}
		fields["type"], _ = json.Marshal(observation.Name)
		observation.Payload, _ = json.Marshal(fields)
	}
	providerError, err := a.observer.classify(observation, event.Type == "error")
	if err != nil {
		return observation, false, err
	}

	return observation, providerError, nil
}
func (a *websocketAttempt) emitEvent(ctx context.Context, body []byte, event websocketAttemptEvent, response websocketAttemptResponse, observation dialect.StreamEvent, providerError bool) error {
	var err error
	a.observer.observeUsageEvent(observation)
	if providerError {
		a.observer.observeError(body, summarizeErrorBody(
			a.recorder.redactor, body, "Upstream WebSocket request failed.",
			resolvedErrorSummarySecretValues(a.input.APIKey, a.input.Group.HeaderRules, a.input.CredentialSecrets...)...,
		))
		body = a.recorder.redactor.Bytes(body, a.input.CredentialSecrets...)
		var fields map[string]json.RawMessage
		if json.Unmarshal(body, &fields) != nil || fields == nil {
			return ErrUpstreamProtocol
		}
		if len(event.StreamID) > 0 {
			// 流名已与客户端本轮核对，不能把合法标识误当密钥改写。
			fields["stream_id"] = event.StreamID
			body, err = json.Marshal(fields)
			if err != nil {
				return err
			}
		}
	}
	if responsealias.Needs(a.input.ExternalModel, a.input.UpstreamModelID) {
		body, err = responsealias.RewriteJSON(protocol.OpenAIResponses, body, a.input.ExternalModel)
		if err != nil {
			return err
		}
	}
	if response.Model != "" {
		a.result.UpstreamReportedModel = response.Model
		a.result.ResponseModelObserved = true
		a.result.ResponseModelMismatch = response.Model != a.input.UpstreamModelID
	}
	if providerError && !a.result.Committed && (a.bufferFirstError || (a.bufferRecoverableError && codexrecovery.Classify(string(body)) != "")) {
		// 先保留已脱敏的错误，待分类及候选选择结束后再决定是否交付。
		// 失败响应不能登记为后续请求的续接目标。
		a.result.Body = append([]byte(nil), body...)
		return nil
	}
	if len(event.Response) > 0 {
		if response.ID != "" {
			if len(response.ID) > 4096 {
				return ErrUpstreamProtocol
			}
			a.s.mu.Lock()
			prior, exists := a.s.parents[response.ID]
			if exists && (prior.lane != a.lane || prior.complete) {
				a.s.mu.Unlock()
				return ErrUpstreamProtocol
			}
			if !exists {
				a.s.parentOrder = append(a.s.parentOrder, response.ID)
			}
			a.s.parents[response.ID] = websocketParent{lane: a.lane, complete: a.observer.sawTerminal && !providerError && a.observer.terminalDisposition == dialect.StreamEventCompleted}
			for len(a.s.parentOrder) > a.s.handler.websocketLimits.responses {
				delete(a.s.parents, a.s.parentOrder[0])
				a.s.parentOrder = a.s.parentOrder[1:]
			}
			a.s.mu.Unlock()
		}
		if !providerError && a.binding.capabilities.StoredResponses && a.onResponse != nil {
			if err := a.onResponse(event.Response); err != nil {
				return err
			}
		}
	}
	if !a.result.Committed {
		a.recorder.recordFirstResponse()
	}

	a.unlock()
	writeStarted := a.input.providerFeedback.beginDownstreamWrite(false)
	err = a.s.emit(ctx, body)
	a.input.providerFeedback.endDownstreamWrite(writeStarted)
	if err != nil {
		return err
	}
	a.result.Committed = true
	a.result.ResponseStarted = true
	a.observer.markTerminalForwarded()

	return nil
}
func (a *websocketAttempt) finalize(ctx context.Context, wsResult execution.WebsocketResult) {
	a.result.DispatchState = wsResult.DispatchState
	a.result.RequestWritten = wsResult.DispatchState == execution.DispatchMaybeSent
	a.result.Header = wsResult.Header
	a.result.ExecutionError = wsResult.Error
	a.result.Usage = a.observer.finalizeUsage()
	a.result.StatusCode = http.StatusOK
	if wsResult.Error != nil {
		copy := wsResult.Error.Clone()
		a.result.ExecutionError = &copy
		if copy.StatusCode >= 400 {
			a.result.StatusCode = copy.StatusCode
		}
		if copy.Hint == "" {
			a.result.ExecutionError.Hint = streamErrorFailureHint(copy.StatusCode, copy.Code)
		}
		a.result.Err = executionFailureError(ctx, &copy)
		a.result.ErrorSummary = copy.Summary
	}
	a.result.Stream = a.observer.endObservation()
	if a.eventProtocolFailure || (wsResult.Error != nil && wsResult.Error.Code == "upstream_protocol_error") {
		a.result.Err = ErrUpstreamProtocol
		a.result.Stream = streamTerminalObservation(StreamEndUpstreamProtocolError)
	} else if !a.observer.sawTerminal {
		if a.result.DispatchState == execution.DispatchNotSent && a.result.ExecutionError != nil {
			// 握手/准备被明确拒绝，尚无业务流；保留原错误供健康和刷新判定。
			a.result.Stream = StreamObservation{}
		} else {
			a.result.Stream = streamTerminalObservation(StreamEndUpstreamTerminated)
			if a.result.Err == nil {
				a.result.Err = fmt.Errorf("%w: missing WebSocket terminal", ErrUpstreamProtocol)
			}
		}
	}

	a.finalizeDisposition(ctx, wsResult)
}
func (a *websocketAttempt) finalizeDisposition(ctx context.Context, wsResult execution.WebsocketResult) {
	knownUpstreamError := wsResult.Error != nil && (wsResult.Error.Kind == execution.ErrorKindHTTP || wsResult.Error.Kind == execution.ErrorKindProvider)
	if len(a.result.Body) > 0 && knownUpstreamError {
		replaySafety := a.result.ExecutionError.ReplaySafety
		a.result.ExecutionError = firstStreamErrorEvidence(a.result.Body, a.result.ExecutionError,
			a.result.StatusCode, "", a.result.ErrorSummary, a.recorder.redactor, a.input.CredentialSecrets)
		// 仅复用错误字段解析，不引入 HTTP 启动缓冲特有的容量拒绝证明。
		a.result.ExecutionError.ReplaySafety = replaySafety
	}
	if !a.observer.terminalForwarded && !knownUpstreamError && (a.timedOut.Load() || errors.Is(ctx.Err(), context.DeadlineExceeded)) {
		a.result.Stream = streamTerminalObservation(StreamEndIdleTimeout)
		a.result.Err = upstreamExecutionTimeoutError{}
		a.result.ExecutionError = &execution.ErrorEvidence{Kind: execution.ErrorKindTimeout, OriginHint: execution.ErrorOriginUpstream, ScopeHint: execution.ErrorScopeRequest, Code: "websocket_timeout", Summary: "WebSocket upstream request timed out."}
	}
	if a.s.ctx.Err() != nil && !a.observer.terminalForwarded {
		a.result.Stream = prioritizeStreamObservation(a.s.ctx, a.s.ctx.Err(), a.result.Stream)
	}
}
