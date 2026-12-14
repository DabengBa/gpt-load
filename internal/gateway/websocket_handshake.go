package gateway

import (
	"context"
	"net/http"
	"net/url"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/gorilla/websocket"

	"gpt-load/internal/platform/utils"
	"gpt-load/internal/protocol"
	"gpt-load/internal/state"
)

func websocketIntent(request *http.Request) bool {
	if request.Method != http.MethodGet || request.URL.Path != "/v1/responses" {
		return false
	}
	for _, field := range [][2]string{{"Upgrade", "websocket"}, {"Connection", "upgrade"}} {
		for _, value := range request.Header.Values(field[0]) {
			for _, token := range strings.Split(value, ",") {
				if strings.EqualFold(strings.TrimSpace(token), field[1]) {
					return true
				}
			}
		}
	}
	for key := range request.Header {
		if strings.HasPrefix(strings.ToLower(key), "sec-websocket-") {
			return true
		}
	}
	return false
}

func websocketOriginAllowed(request *http.Request, snapshot *state.ConfigSnapshot) bool {
	origin := strings.TrimSpace(request.Header.Get("Origin"))
	if origin == "" {
		return true
	}
	if snapshot != nil && snapshot.Settings.CORS.Enabled {
		allowed, wildcard := matchCORSOrigin(origin, snapshot.Settings.CORS.AllowedOrigins)
		if wildcard {
			return true
		}
		return allowed
	}
	parsed, err := url.Parse(origin)
	return err == nil && parsed.User == nil && (parsed.Scheme == "http" || parsed.Scheme == "https") && strings.EqualFold(parsed.Host, request.Host)
}

var reasonWebsocketDisabled = reason{403, "websocket_disabled", "Responses WebSocket is disabled for the available groups."}

func websocketGroupEnabled(snapshot *state.ConfigSnapshot, key state.AccessKeyView, groupID uint) bool {
	if snapshot == nil {
		return false
	}
	group, exists := snapshot.Groups[groupID]
	if !exists || !snapshot.GroupCatalog[groupID].Enabled || !group.ResponsesWebsocketEnabled || !group.ResolvedTarget.ResponsesWebsocket.Native {
		return false
	}
	if _, allowed := key.Filters.Groups[groupID]; len(key.Filters.Groups) > 0 && !allowed {
		return false
	}
	if _, allowed := key.Filters.Protocols[protocol.OpenAIResponses]; len(key.Filters.Protocols) > 0 && !allowed {
		return false
	}
	return true
}

func hasEnabledWebsocketGroup(snapshot *state.ConfigSnapshot, key state.AccessKeyView) bool {
	if snapshot != nil {
		for groupID := range snapshot.Groups {
			if websocketGroupEnabled(snapshot, key, groupID) {
				return true
			}
		}
	}
	return false
}

func (h *Handler) handleWebsocket(c *gin.Context, requestContext *dataPlaneRequestContext) {
	if !hasEnabledWebsocketGroup(requestContext.snapshot, requestContext.accessKey) {
		_ = h.writeReason(c, reasonWebsocketDisabled)
		return
	}
	limits := h.websocketLimits
	if !h.websocketBudget.connection(requestContext.accessKey.ID, limits, 1) {
		_ = h.writeReason(c, reason{503, "websocket_connection_limit", "WebSocket connection limit reached."})
		return
	}
	defer h.websocketBudget.connection(requestContext.accessKey.ID, limits, -1)
	upgrader := websocket.Upgrader{HandshakeTimeout: h.writeTimeout, CheckOrigin: func(r *http.Request) bool { return websocketOriginAllowed(r, requestContext.snapshot) }}
	conn, err := upgrader.Upgrade(c.Writer, c.Request, nil)
	if err != nil {
		return
	}
	m := sharedGatewayMetrics()
	m.websocketStarted()
	defer m.websocketStopped()
	ctx, cancel := context.WithCancel(c.Request.Context())
	s := &websocketConnection{handler: h, conn: conn, request: c.Request.Clone(ctx), ctx: ctx, cancel: cancel, keyID: requestContext.accessKey.ID, write: make(chan struct{}, 1), bind: make(chan struct{}, 1), parents: make(map[string]websocketParent), accepting: true, bindingStopped: make(chan struct{}, 1)}
	for hash, key := range requestContext.snapshot.AccessKeysByHash {
		if key.ID == s.keyID {
			s.keyHash = hash
			break
		}
	}
	conn.SetReadLimit(int64(limits.message))
	stop := context.AfterFunc(ctx, func() {
		_ = conn.Close()
		s.mu.Lock()
		binding := s.binding
		s.mu.Unlock()
		if binding != nil {
			_ = binding.session.Close()
		}
	})
	defer func() {
		cancel()
		_ = conn.Close()
		s.mu.Lock()
		binding := s.binding
		s.mu.Unlock()
		if binding != nil {
			_ = binding.session.Close()
		}
		s.workers.Wait()
		stop()
	}()
	s.run()
}

func (s *websocketConnection) authorized(snapshot *state.ConfigSnapshot) (state.AccessKeyView, bool) {
	if snapshot == nil {
		return state.AccessKeyView{}, false
	}
	key, ok := snapshot.AccessKeysByHash[s.keyHash]
	if !ok || key.ID != s.keyID || key.Status != state.AccessKeyStatusActive || (key.ExpiresAtMS != nil && s.handler.now().UnixMilli() >= *key.ExpiresAtMS) || !websocketOriginAllowed(s.request, snapshot) {
		return key, false
	}
	if len(key.AllowedPeerCIDRs) > 0 {
		peer, err := utils.NormalizePeerIP(s.request.RemoteAddr)
		if err != nil || !utils.AllowedCIDRsContain(key.AllowedPeerCIDRs, peer) {
			return key, false
		}
	}
	return key, true
}
