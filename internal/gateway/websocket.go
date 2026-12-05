package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"

	"sync"
	"time"
	"unicode/utf8"

	"github.com/gorilla/websocket"
	"github.com/sirupsen/logrus"

	"gpt-load/internal/accessquota"
	"gpt-load/internal/execution"
	"gpt-load/internal/platform/utils"

	"gpt-load/internal/state"
)

type websocketLimits struct {
	connections, perKey, lanes, active, pending, message, input, globalInput, responses int
	firstRequest, idle                                                                  time.Duration
}

func defaultWebsocketLimits() websocketLimits {
	return websocketLimits{connections: 128, perKey: 32, lanes: 32, active: 16, pending: 32, message: 10 << 20, input: 16 << 20, globalInput: 64 << 20, responses: 1024, firstRequest: 30 * time.Second}
}

type websocketBudget struct {
	mu                 sync.Mutex
	connections, input int
	keys               map[uint]int
}

func (b *websocketBudget) connection(key uint, limits websocketLimits, delta int) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if delta > 0 && (b.connections >= limits.connections || b.keys[key] >= limits.perKey) {
		return false
	}
	if b.keys == nil {
		b.keys = make(map[uint]int)
	}
	b.connections += delta
	b.keys[key] += delta
	if b.keys[key] == 0 {
		delete(b.keys, key)
	}
	return true
}

// reserveInput 计入完整消息及参数覆盖后的增长量，不重复计算同一逻辑请求的副本。
func (s *websocketConnection) reserveInput(delta int) bool {
	b := &s.handler.websocketBudget
	limits := s.handler.websocketLimits
	b.mu.Lock()
	defer b.mu.Unlock()
	if delta > 0 && (b.input+delta > limits.globalInput || s.inputBytes+delta > limits.input) {
		return false
	}
	b.input += delta
	s.inputBytes += delta
	return true
}

type websocketTurn struct {
	body    []byte
	lane    string
	model   string
	started time.Time
}
type websocketFinished struct{ lane string }
type websocketParent struct {
	lane     string
	complete bool
}
type websocketBinding struct {
	monitor      sync.Once
	session      execution.WebsocketSession
	ref          state.CredentialRef
	channel      string
	target       string
	proxy        string
	headers      string
	capabilities execution.WebsocketCapabilities
}

func (s *websocketConnection) watchBinding(binding *websocketBinding) {
	binding.monitor.Do(func() {
		s.workers.Add(1)
		go func() {
			defer s.workers.Done()
			select {
			case <-binding.session.Done():
				if s.markBindingUnavailable(binding) {
					select {
					case s.bindingStopped <- struct{}{}:
					case <-s.ctx.Done():
					}
				}
			case <-s.ctx.Done():
			}
		}()
	})
}

type websocketConnection struct {
	inputBytes  int // 受 handler.websocketBudget.mu 保护。
	handler     *Handler
	conn        *websocket.Conn
	request     *http.Request
	keyID       uint
	keyHash     string
	ctx         context.Context
	cancel      context.CancelFunc
	write       chan struct{}
	bind        chan struct{}
	mu          sync.Mutex
	binding     *websocketBinding
	parents     map[string]websocketParent
	parentOrder []string
	// accepting 和 registered 由 mu 保护，覆盖读取、排队及执行中的请求。
	accepting      bool
	registered     int
	closeOnce      sync.Once
	closeErr       error
	bindingStopped chan struct{}
	workers        sync.WaitGroup
	firstRequest   *time.Timer
}

func (s *websocketConnection) registerTurn() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.accepting || s.ctx.Err() != nil {
		return false
	}
	s.registered++
	return true
}

func (s *websocketConnection) finishTurn() {
	s.mu.Lock()
	if s.registered > 0 {
		s.registered--
	}
	s.mu.Unlock()
}

func (s *websocketConnection) reserveReconnect() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.registered != 1 || s.ctx.Err() != nil {
		return false
	}
	s.accepting = false
	return true
}

func (s *websocketConnection) markBindingUnavailable(binding *websocketBinding) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.binding != binding {
		return false
	}
	s.accepting = false
	return true
}

// 单个读协程只持有一条受预算约束的消息；队列与同流调度均由 run 持有。
func (s *websocketConnection) readMessages(out chan<- websocketTurn) {
	defer s.workers.Done()
	cancelOnExit := true
	defer func() {
		if cancelOnExit {
			s.cancel()
		}
	}()
	limits := s.handler.websocketLimits
	scratch := make([]byte, 32<<10)
	for {
		kind, reader, err := s.conn.NextReader()
		if err != nil {
			return
		}
		if !s.registerTurn() {
			// 服务端冻结后由当前请求完成收尾；真实读错误仍及时取消。
			cancelOnExit = false
			return
		}
		// 已登记消息在错误退出时先关闭或取消，再注销，避免其他请求抢先通知重连。
		if kind != websocket.TextMessage {
			_, _ = s.closeWith(websocket.CloseUnsupportedData, "Text JSON is required.")
			s.finishTurn()
			return
		}
		var body []byte
		for {
			n, readErr := reader.Read(scratch)
			if n > 0 {
				if len(body)+n > limits.message || !s.reserveInput(n) {
					s.reserveInput(-len(body))
					_, _ = s.closeWith(websocket.CloseTryAgainLater, "WebSocket input limit reached.")
					s.finishTurn()
					return
				}
				body = append(body, scratch[:n]...)
			}
			if readErr != nil {
				if !errors.Is(readErr, io.EOF) {
					s.reserveInput(-len(body))
					s.cancel()
					s.finishTurn()
					return
				}
				break
			}
		}
		turn := websocketTurn{body: body, started: s.handler.requestNow()}
		var envelope map[string]json.RawMessage
		if !utf8.Valid(body) || json.Unmarshal(body, &envelope) != nil || envelope == nil {
			s.reserveInput(-len(body))
			_, _ = s.closeWith(websocket.CloseInvalidFramePayloadData, "A JSON object is required.")
			s.finishTurn()
			return
		} else if raw, ok := envelope["stream_id"]; ok {
			if json.Unmarshal(raw, &turn.lane) != nil || !validWebsocketLane(turn.lane) {
				s.reserveInput(-len(body))
				_, _ = s.closeWith(websocket.ClosePolicyViolation, "Invalid stream_id.")
				s.finishTurn()
				return
			}
		}
		if raw, exists := envelope["model"]; exists {
			if json.Unmarshal(raw, &turn.model) != nil || len(turn.model) > maxDataPlaneModelBytes {
				turn.model = ""
			}
		}
		select {
		case out <- turn:
		case <-s.ctx.Done():
			s.reserveInput(-len(body))
			s.finishTurn()
			return
		}
	}
}

func validWebsocketLane(lane string) bool {
	if len(lane) == 0 || len(lane) > 256 {
		return false
	}
	for _, c := range lane {
		if (c < 'a' || c > 'z') && (c < 'A' || c > 'Z') && (c < '0' || c > '9') && c != '_' && c != '-' && c != '.' {
			return false
		}
	}
	return true
}

func (s *websocketConnection) dispatchTurn(turn websocketTurn, finished chan<- websocketFinished) bool {
	// 派发与绑定失效共用锁，冻结后不再启动排队请求。
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.accepting || s.ctx.Err() != nil {
		return false
	}
	s.workers.Add(1)
	go func() {
		defer s.workers.Done()
		defer s.reserveInput(-len(turn.body))
		s.executeTurn(turn)
		s.finishTurn()
		select {
		case finished <- websocketFinished{lane: turn.lane}:
		case <-s.ctx.Done():
		}
	}()
	return true
}

func (s *websocketConnection) refreshConfiguration(snapshot *state.ConfigSnapshot, expiry *time.Timer) bool {
	key, ok := s.authorized(snapshot)
	if !ok {
		_, _ = s.closeWith(websocket.ClosePolicyViolation, "WebSocket authorization expired.")
		return false
	}
	s.mu.Lock()
	binding := s.binding
	s.mu.Unlock()
	enabled := false
	if binding != nil {
		// 分组停用、删除或 WS 关闭时即时中止；其余路由条件在下一轮检查。
		group, exists := snapshot.Groups[binding.ref.GroupID]
		enabled = exists && group.ResponsesWebsocketEnabled
	} else {
		enabled = hasEnabledWebsocketGroup(snapshot, key)
	}
	if !enabled {
		_, _ = s.closeWith(websocket.ClosePolicyViolation, reasonWebsocketDisabled.Message)
		return false
	}
	expiry.Stop()
	if key.ExpiresAtMS != nil {
		expiry.Reset(time.Until(time.UnixMilli(*key.ExpiresAtMS)))
	}
	return true
}

type websocketRunQueue struct {
	queues  map[string][]websocketTurn
	lanes   *[]string
	pending *int
}

func (s *websocketConnection) enqueueTurn(turn websocketTurn, idle *time.Timer, state websocketRunQueue) bool {
	queues, lanes, pending := state.queues, state.lanes, state.pending
	limits := s.handler.websocketLimits
	idle.Stop()
	if _, exists := queues[turn.lane]; !exists {
		named := 0
		for _, name := range *lanes {
			if name != "" {
				named++
			}
		}
		if turn.lane != "" && named >= limits.lanes {
			s.reserveInput(-len(turn.body))
			turn.body = nil
			// 新流尚无活动轮，拒绝可直接归属，不占用新的历史流名。
			value := reason{400, "websocket_stream_limit_reached", "WebSocket stream limit reached. Reuse an existing stream_id or open a new connection."}
			key, authorized := s.authorized(s.handler.manager.Current())
			if !authorized {
				value = reasonInvalidAccessKey
			} else if !s.handler.limiter.Allow(key.ID, key.RPMLimit).Allowed {
				value = reasonAccessKeyRateLimited
			}
			recorder := s.newTurnRecorder(turn)
			recorder.completeReason(value)
			recorder.emit()
			s.emitReason(turn.lane, value)
			// 错误交付完成前仍属未完成请求，阻止其他轮次提前关闭连接。
			s.finishTurn()
			if !authorized {
				s.cancel()
			}
			return false
		}
		queues[turn.lane] = nil
		*lanes = append(*lanes, turn.lane)
	}
	if *pending >= limits.pending {
		s.reserveInput(-len(turn.body))
		s.finishTurn()
		_, _ = s.closeWith(websocket.CloseTryAgainLater, "WebSocket queue limit reached.")
		return true
	}
	queues[turn.lane] = append(queues[turn.lane], turn)
	*pending++
	return false
}

type websocketDispatchState struct {
	lanes              []string
	queues             map[string][]websocketTurn
	busy               map[string]bool
	active, pending    *int
	bindingUnavailable bool
	finished           chan<- websocketFinished
}

func (s *websocketConnection) dispatchQueuedTurns(state websocketDispatchState) {
	for _, lane := range state.lanes {
		q := state.queues[lane]
		if state.bindingUnavailable || state.busy[lane] || len(q) == 0 || *state.active >= s.handler.websocketLimits.active {
			continue
		}
		turn := q[0]
		if !s.dispatchTurn(turn, state.finished) {
			continue
		}
		q[0] = websocketTurn{}
		state.queues[lane] = q[1:]
		*state.pending--
		*state.active++
		state.busy[lane] = true
	}
}

func (s *websocketConnection) run() {
	limits := s.handler.websocketLimits
	messages := make(chan websocketTurn)
	finished := make(chan websocketFinished, limits.active)
	s.workers.Add(1)
	go s.readMessages(messages)
	queues := make(map[string][]websocketTurn)
	busy := make(map[string]bool)
	lanes := make([]string, 0, limits.lanes+1)
	active, pending := 0, 0
	first := time.NewTimer(limits.firstRequest)
	s.firstRequest = first
	defer first.Stop()
	idle := time.NewTimer(time.Hour)
	idle.Stop()
	defer idle.Stop()
	expiry := time.NewTimer(time.Hour)
	expiry.Stop()
	defer expiry.Stop()
	snapshot, updates := s.handler.manager.CurrentWithUpdates()
	if !s.refreshConfiguration(snapshot, expiry) {
		return
	}
	defer func() {
		for _, q := range queues {
			for _, turn := range q {
				recorder := s.newTurnRecorder(turn)
				recorder.completeCanceled(s.ctx, 0, -1)
				recorder.emit()
				s.reserveInput(-len(turn.body))
				s.finishTurn()
			}
		}
	}()
	bindingUnavailable := false
	for {
		if s.ctx.Err() != nil {
			return
		}
		s.dispatchQueuedTurns(websocketDispatchState{lanes, queues, busy, &active, &pending, bindingUnavailable, finished})
		select {
		case turn := <-messages:
			if s.enqueueTurn(turn, idle, websocketRunQueue{queues, &lanes, &pending}) {
				return
			}
		case done := <-finished:
			active--
			busy[done.lane] = false
			if bindingUnavailable && active == 0 {
				s.cancel()
				return
			}
			if active == 0 && pending == 0 && limits.idle > 0 {
				idle.Reset(limits.idle)
			}
		case <-s.bindingStopped:
			bindingUnavailable = true
			if active == 0 {
				s.cancel()
				return
			}
		case <-updates:
			snapshot, updates = s.handler.manager.CurrentWithUpdates()
			if !s.refreshConfiguration(snapshot, expiry) {
				return
			}
		case <-expiry.C:
			_, _ = s.closeWith(websocket.ClosePolicyViolation, "WebSocket authorization expired.")
			return
		case <-first.C:
			_, _ = s.closeWith(websocket.CloseGoingAway, "First request timed out.")
			return
		case <-idle.C:
			_, _ = s.closeWith(websocket.CloseGoingAway, "WebSocket conversation is idle.")
			return
		case <-s.ctx.Done():
			return
		}
	}
}

func (s *websocketConnection) closeWith(code int, message string) (bool, error) {
	wrote := false
	s.closeOnce.Do(func() {
		wrote = true
		s.closeErr = s.conn.WriteControl(websocket.CloseMessage, websocket.FormatCloseMessage(code, message), time.Now().Add(s.handler.writeTimeout))
		s.cancel()
	})
	return wrote, s.closeErr
}

func (s *websocketConnection) requestClientReconnect(requestID, ruleID, retryDirective string) {
	wrote, err := s.closeWith(websocket.CloseTryAgainLater, "Reconnect to retry the request.")
	result := "sent"
	level := logrus.InfoLevel
	if !wrote || err != nil {
		result = "failed"
		level = logrus.WarnLevel
	}
	utils.LogPlaneBestEffort(s.handler.logger, level, utils.LogPlaneData, logrus.Fields{
		"event":           "ws_reconnect_requested",
		"request_id":      requestID,
		"rule_id":         ruleID,
		"retry_directive": retryDirective,
		"close_code":      websocket.CloseTryAgainLater,
		"write_result":    result,
	}, "Requested WebSocket client reconnect")
}
func (s *websocketConnection) emit(ctx context.Context, body []byte) error {
	select {
	case s.write <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	case <-s.ctx.Done():
		return s.ctx.Err()
	}
	defer func() { <-s.write }()
	deadline := time.Now().Add(s.handler.writeTimeout)
	if until, ok := ctx.Deadline(); ok && until.Before(deadline) {
		deadline = until
	}
	if err := s.conn.SetWriteDeadline(deadline); err != nil {
		s.cancel()
		return err
	}
	if err := s.conn.WriteMessage(websocket.TextMessage, body); err != nil {
		s.cancel()
		return err
	}
	return nil
}
func (s *websocketConnection) emitReason(lane string, value reason) {
	s.emitReasonUntil(lane, value, time.Time{})
}

func (s *websocketConnection) emitAccessQuotaReason(lane string, decision accessquota.Decision) {
	body := accessKeyCostLimitResponse(decision)
	s.emitError(lane, reasonAccessKeyCostLimitExceeded.Status, body.Error, &body.Data)
}

func (s *websocketConnection) emitReasonUntil(lane string, value reason, until time.Time) {
	errorType := "invalid_request_error"
	switch {
	case value.Code == reasonAccessKeyCostLimitExceeded.Code:
		errorType = "usage_limit_reached"
	case value.Status == http.StatusTooManyRequests:
		errorType = "rate_limit_error"
	case value.Status == http.StatusUnauthorized:
		errorType = "authentication_error"
	case value.Status == http.StatusForbidden:
		errorType = "permission_error"
	case value.Status >= http.StatusInternalServerError:
		errorType = "server_error"
	}
	detail := accessKeyCostLimitClientError{Type: errorType, Code: value.Code, Message: value.Message}
	if !until.IsZero() {
		seconds := (until.UnixMilli() + 999) / 1000
		detail.ResetsAt = &seconds
	}
	s.emitError(lane, value.Status, detail, nil)
}

func (s *websocketConnection) emitError(lane string, status int, detail accessKeyCostLimitClientError, data *accessKeyCostLimitErrorData) {
	body, err := json.Marshal(struct {
		Type     string                        `json:"type"`
		StreamID string                        `json:"stream_id,omitempty"`
		Status   int                           `json:"status"`
		Error    accessKeyCostLimitClientError `json:"error"`
		Data     *accessKeyCostLimitErrorData  `json:"data,omitempty"`
	}{Type: "error", StreamID: lane, Status: status, Error: detail, Data: data})
	if err == nil {
		_ = s.emit(s.ctx, body)
	} else {
		s.cancel()
	}
}
