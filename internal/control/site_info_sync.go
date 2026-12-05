package control

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"sync"
	"time"

	"gorm.io/gorm"

	"gpt-load/internal/platform/httpclient"
	"gpt-load/internal/storage/models"
)

const siteInfoRefreshInterval = 60 * time.Minute
const siteInfoSyncTimeout = 45 * time.Second
const siteInfoMaxConcurrentSyncs = 8

// fetchSiteJSON never follows redirects, so site credentials cannot be forwarded
// to a different origin. Error text intentionally excludes response bodies and URLs.
type siteJSONRequest struct {
	root   string
	path   string
	userID string
	token  string
	result any
}

func fetchSiteJSON(
	ctx context.Context,
	client *http.Client,
	request siteJSONRequest,
) error {
	safeClient := *client
	safeClient.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	for attempt := 0; attempt < 2; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, request.root+request.path, nil)
		if err != nil {
			return fmt.Errorf("invalid site request")
		}
		if request.token != "" {
			auth := request.token
			if attempt == 1 {
				auth = "Bearer " + request.token
			}
			req.Header.Set("Authorization", auth)
			req.Header.Set("New-Api-User", request.userID)
		}
		resp, err := safeClient.Do(req)
		if err != nil {
			return fmt.Errorf("site request failed")
		}
		if resp.StatusCode == http.StatusUnauthorized && attempt == 0 &&
			request.token != "" && !strings.HasPrefix(request.token, "Bearer ") {
			_ = resp.Body.Close()
			continue
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			_ = resp.Body.Close()
			return fmt.Errorf("site returned HTTP %d", resp.StatusCode)
		}
		var envelope struct {
			Success bool            `json:"success"`
			Data    json.RawMessage `json:"data"`
		}
		err = json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&envelope)
		_ = resp.Body.Close()
		if err != nil || !envelope.Success || len(envelope.Data) == 0 || bytes.Equal(bytes.TrimSpace(envelope.Data), []byte("null")) {
			return fmt.Errorf("invalid site response")
		}
		if err = json.Unmarshal(envelope.Data, request.result); err != nil {
			return fmt.Errorf("invalid site response data")
		}
		return nil
	}
	return fmt.Errorf("site unauthorized")
}

func parseSiteTokens(raw json.RawMessage) ([]siteToken, error) {
	var tokens []siteToken
	if bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil, fmt.Errorf("invalid token list")
	}
	if err := json.Unmarshal(raw, &tokens); err == nil {
		return tokens, nil
	}
	var page struct {
		Items json.RawMessage `json:"items"`
		Data  json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(raw, &page); err != nil {
		return nil, err
	}
	if len(page.Items) != 0 {
		raw = page.Items
	} else {
		raw = page.Data
	}
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil, fmt.Errorf("missing token list")
	}
	if err := json.Unmarshal(raw, &tokens); err != nil {
		return nil, err
	}
	return tokens, nil
}

func sanitizeSiteError(err error, token string) string {
	if err == nil {
		return ""
	}
	message := err.Error()
	if token != "" {
		message = strings.ReplaceAll(message, token, "[REDACTED]")
	}
	runes := []rune(message)
	if len(runes) > 240 {
		runes = runes[:240]
	}
	return string(runes)
}

func siteInfoAmount(quota int64, quotaPerUnit float64, currencyType, customSymbol string, customRate, usdRate float64) (string, float64) {
	if quotaPerUnit <= 0 {
		quotaPerUnit = 500000
	}
	amount := float64(quota) / quotaPerUnit
	if currencyType == "CUSTOM" && customSymbol != "" && customRate > 0 {
		return customSymbol, amount * customRate
	}
	if currencyType == "CNY" && usdRate > 0 {
		return "¥", amount * usdRate
	}
	return "$", amount
}

type SiteInfoSyncCoordinator struct {
	service *Service
	clients *httpclient.HTTPClientManager
	wake    chan struct{}
	mu      sync.Mutex
	active  map[uint]struct{}
	workers sync.WaitGroup
	timeout time.Duration
}

func NewSiteInfoSyncCoordinator(service *Service, clients *httpclient.HTTPClientManager) *SiteInfoSyncCoordinator {
	c := &SiteInfoSyncCoordinator{service: service, clients: clients, wake: make(chan struct{}, 1), active: make(map[uint]struct{}), timeout: siteInfoSyncTimeout}
	service.siteInfoSync = c
	return c
}
func (c *SiteInfoSyncCoordinator) RequestGroupSync(_ uint) {
	select {
	case c.wake <- struct{}{}:
	default:
	}
}
func (c *SiteInfoSyncCoordinator) Run(ctx context.Context) {
	ticker := time.NewTicker(time.Minute)
	defer ticker.Stop()
	defer c.workers.Wait()
	c.scan(ctx)
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			c.scan(ctx)
		case <-c.wake:
			c.scan(ctx)
		}
	}
}
func (c *SiteInfoSyncCoordinator) scan(ctx context.Context) {
	var configs []models.GroupSiteConfig
	now := c.service.now().UTC().UnixMilli()
	if err := c.service.db.WithContext(ctx).Where("access_token <> '' AND user_id <> '' AND site_root_url <> '' AND (status = ? OR last_attempt_at_ms IS NULL OR last_attempt_at_ms <= ?)", "pending", now-siteInfoRefreshInterval.Milliseconds()).Order("CASE WHEN last_attempt_at_ms IS NULL THEN 0 ELSE 1 END").Order("last_attempt_at_ms ASC").Order("group_id ASC").Find(&configs).Error; err != nil {
		return
	}
	for _, cfg := range configs {
		if ctx.Err() != nil {
			return
		}
		c.mu.Lock()
		if _, exists := c.active[cfg.GroupID]; exists {
			c.mu.Unlock()
			continue
		}
		if len(c.active) >= siteInfoMaxConcurrentSyncs {
			c.mu.Unlock()
			return
		}
		id := cfg.GroupID
		c.active[id] = struct{}{}
		c.workers.Add(1)
		c.mu.Unlock()
		go func() {
			defer c.workers.Done()
			_ = c.syncGroup(ctx, id)
			c.mu.Lock()
			delete(c.active, id)
			c.mu.Unlock()
			if ctx.Err() == nil {
				c.RequestGroupSync(id)
			}
		}()
	}
}

type siteStatus struct {
	SystemName    json.RawMessage `json:"system_name"`
	QuotaPerUnit  json.RawMessage `json:"quota_per_unit"`
	DisplayType   json.RawMessage `json:"quota_display_type"`
	CurrencyType  json.RawMessage `json:"currency_type"`
	CustomSymbol  json.RawMessage `json:"custom_currency_symbol"`
	CustomRate    json.RawMessage `json:"custom_currency_exchange_rate"`
	USDRate       json.RawMessage `json:"usd_exchange_rate"`
	Announcements json.RawMessage `json:"announcements"`
}

type siteAnnouncement struct {
	Content     string          `json:"content"`
	PublishDate json.RawMessage `json:"publishDate"`
	Type        json.RawMessage `json:"type"`
	Extra       json.RawMessage `json:"extra"`
}

func siteDedup(source string, values ...string) string {
	sum := sha256.Sum256([]byte(strings.Join(append([]string{source}, values...), "\x00")))
	return source + ":" + hex.EncodeToString(sum[:])
}
func siteEventAt(value string, fallback int64) int64 {
	if t, err := time.Parse(time.RFC3339, value); err == nil {
		return t.UnixMilli()
	}
	return fallback
}

type siteSyncCoreData struct {
	user struct {
		Quota *int64 `json:"quota"`
		Group string `json:"group"`
	}
}

func (c *SiteInfoSyncCoordinator) siteSyncClient(
	ctx context.Context,
	group models.Group,
) (*http.Client, error) {
	_, proxy, err := c.service.resolveGroupProxy(ctx, c.service.db, group)
	if err != nil {
		return nil, fmt.Errorf("site proxy resolution failed")
	}
	client, err := c.clients.NewClientForOutboundProxy(&httpclient.Config{
		RequestTimeout: 30 * time.Second, DisableRedirects: true,
	}, proxy)
	if err != nil {
		return nil, fmt.Errorf("site client configuration failed")
	}
	return client, nil
}

func (c *SiteInfoSyncCoordinator) fetchSiteSyncCore(
	ctx context.Context,
	client *http.Client,
	cfg models.GroupSiteConfig,
	token string,
	started time.Time,
) (siteSyncCoreData, error) {
	var data siteSyncCoreData
	coreCtx, coreCancel := context.WithDeadline(ctx, started.Add(c.timeout*7/10))
	err := fetchSiteJSON(coreCtx, client, siteJSONRequest{
		root: cfg.SiteRootURL, path: "/api/user/self", userID: cfg.UserID, token: token, result: &data.user,
	})
	coreTimedOut := coreCtx.Err() == context.DeadlineExceeded
	coreCancel()
	if err != nil {
		if coreTimedOut && ctx.Err() == nil {
			return siteSyncCoreData{}, fmt.Errorf("site sync timed out")
		}
		return siteSyncCoreData{}, fmt.Errorf("%s", sanitizeSiteError(err, token))
	}
	if data.user.Quota == nil {
		return siteSyncCoreData{}, fmt.Errorf("invalid site response data")
	}
	return data, nil
}

func (c *SiteInfoSyncCoordinator) siteSyncOptionalFetcher(
	optionalCtx context.Context,
	client *http.Client,
	siteRoot string,
) func(path, userID, token string, result any) error {
	return func(path, userID, token string, result any) error {
		limit := c.timeout / 8
		if limit > 5*time.Second {
			limit = 5 * time.Second
		}
		requestCtx, requestCancel := context.WithTimeout(optionalCtx, limit)
		defer requestCancel()
		return fetchSiteJSON(requestCtx, client, siteJSONRequest{
			root: siteRoot, path: path, userID: userID, token: token, result: result,
		})
	}
}

func (c *SiteInfoSyncCoordinator) fetchSiteSyncStatus(
	optionalFetch func(path, userID, token string, result any) error,
) (siteStatus, error) {
	var status siteStatus
	err := optionalFetch("/api/status", "", "", &status)
	return status, err
}

func parseSiteSyncStatus(
	fallbackName string,
	status siteStatus,
	statusOK bool,
) (string, bool, float64, string, string, float64, float64) {
	conversionOK := statusOK
	var quotaPerUnit float64
	if conversionOK && len(status.QuotaPerUnit) != 0 {
		if bytes.Equal(bytes.TrimSpace(status.QuotaPerUnit), []byte("null")) ||
			json.Unmarshal(status.QuotaPerUnit, &quotaPerUnit) != nil {
			conversionOK = false
		}
	}
	siteName := fallbackName
	if statusOK && len(status.SystemName) != 0 {
		var name string
		if json.Unmarshal(status.SystemName, &name) == nil &&
			!bytes.Equal(bytes.TrimSpace(status.SystemName), []byte("null")) {
			siteName = name
		}
	}
	parseOptional := func(raw json.RawMessage, target any) bool {
		return len(raw) == 0 ||
			(!bytes.Equal(bytes.TrimSpace(raw), []byte("null")) && json.Unmarshal(raw, target) == nil)
	}
	var currencyType, customSymbol string
	var customRate, usdRate float64
	if conversionOK {
		if len(status.DisplayType) != 0 {
			conversionOK = parseOptional(status.DisplayType, &currencyType)
		} else {
			conversionOK = parseOptional(status.CurrencyType, &currencyType)
		}
		if conversionOK && currencyType == "CNY" {
			conversionOK = parseOptional(status.USDRate, &usdRate)
		}
		if conversionOK && currencyType == "CUSTOM" {
			conversionOK = parseOptional(status.CustomSymbol, &customSymbol) &&
				parseOptional(status.CustomRate, &customRate)
		}
	}
	return siteName, conversionOK, quotaPerUnit, currencyType, customSymbol, customRate, usdRate
}

func (c *SiteInfoSyncCoordinator) enrichSiteSyncUser(
	ctx context.Context,
	optionalFetch func(path, userID, token string, result any) error,
	group models.Group,
	id uint,
	cfg models.GroupSiteConfig,
	token, userGroup string,
) (string, string, *float64, error) {
	tokenGroup, effectiveGroup := "", ""
	var enrichmentErr error
	var credential models.Credential
	if c.service.db.WithContext(ctx).Where("group_id = ?", id).First(&credential).Error == nil {
		_, apiKey, decodeErr := c.service.decodeCredential(group, credential)
		if decodeErr == nil && len(strings.TrimPrefix(apiKey, "sk-")) >= 8 {
			var tokens []siteToken
			complete := false
			for page := 1; page <= 100; page++ {
				var raw json.RawMessage
				if err := optionalFetch(fmt.Sprintf("/api/token/?p=%d&size=100", page), cfg.UserID, token, &raw); err != nil {
					enrichmentErr = err
					break
				}
				items, err := parseSiteTokens(raw)
				if err != nil {
					enrichmentErr = fmt.Errorf("invalid site token data")
					break
				}
				tokens = append(tokens, items...)
				if len(items) < 100 {
					complete = true
					break
				}
			}
			if complete {
				tokenGroup, effectiveGroup = siteInfoTokenGroup(apiKey, userGroup, tokens)
			} else if enrichmentErr == nil {
				enrichmentErr = fmt.Errorf("site token pagination limit exceeded")
			}
		}
	}
	var ratio *float64
	if effectiveGroup != "" && effectiveGroup != "auto" {
		var raw map[string]json.RawMessage
		if err := optionalFetch("/api/user/self/groups", cfg.UserID, token, &raw); err == nil {
			if value, ok := raw[effectiveGroup]; ok {
				var number *float64
				if json.Unmarshal(value, &number) == nil && number != nil {
					ratio = number
				} else {
					var object struct {
						Ratio *float64 `json:"ratio"`
					}
					if json.Unmarshal(value, &object) == nil && object.Ratio != nil {
						ratio = object.Ratio
					}
				}
			}
			if ratio == nil || math.IsNaN(*ratio) || math.IsInf(*ratio, 0) {
				enrichmentErr = fmt.Errorf("invalid site group ratio data")
			}
		} else {
			enrichmentErr = err
		}
	}
	return tokenGroup, effectiveGroup, ratio, enrichmentErr
}

func (c *SiteInfoSyncCoordinator) syncGroup(ctx context.Context, id uint) error {
	parent := ctx
	ctx, cancel := context.WithTimeout(ctx, c.timeout)
	started := time.Now()
	defer cancel()
	s := c.service
	var cfg models.GroupSiteConfig
	if err := s.db.WithContext(ctx).Where("group_id = ?", id).Take(&cfg).Error; err != nil {
		return err
	}
	defer func() {
		if ctx.Err() == context.DeadlineExceeded && parent.Err() == nil {
			_ = c.storeSiteFailure(parent, cfg, "site sync timed out")
		}
	}()
	var group models.Group
	if err := s.db.WithContext(ctx).First(&group, id).Error; err != nil {
		return err
	}
	token, err := s.encryption.Decrypt(cfg.AccessToken)
	if err != nil {
		return c.storeSiteFailure(ctx, cfg, "site credential decryption failed")
	}
	client, err := c.siteSyncClient(ctx, group)
	if err != nil {
		return c.storeSiteFailure(ctx, cfg, err.Error())
	}
	data, err := c.fetchSiteSyncCore(ctx, client, cfg, token, started)
	if err != nil {
		return c.storeSiteFailure(ctx, cfg, err.Error())
	}
	optionalCtx, optionalCancel := context.WithDeadline(ctx, started.Add(c.timeout*85/100))
	defer optionalCancel()
	optionalFetch := c.siteSyncOptionalFetcher(optionalCtx, client, cfg.SiteRootURL)
	status, statusErr := c.fetchSiteSyncStatus(optionalFetch)
	statusOK := statusErr == nil
	siteName, conversionOK, quotaPerUnit, currencyType, customSymbol, customRate, usdRate := parseSiteSyncStatus(cfg.SiteName, status, statusOK)
	var announcements []json.RawMessage
	announcementsOK := statusOK
	if announcementsOK && len(status.Announcements) != 0 {
		announcementsOK = json.Unmarshal(status.Announcements, &announcements) == nil
		if !announcementsOK {
			statusErr = fmt.Errorf("invalid site announcement data")
		}
	}
	var notice string
	noticeErr := optionalFetch("/api/notice", "", "", &notice)
	noticeOK := noticeErr == nil
	ensureSiteSyncUserGroup(&data.user)
	tokenGroup, effectiveGroup, ratio, enrichmentErr := c.enrichSiteSyncUser(ctx, optionalFetch, group, id, cfg, token, data.user.Group)
	now := s.now().UTC().UnixMilli()
	var storedAmount, storedQuotaPerUnit any
	symbol := ""
	if conversionOK {
		var amountOK bool
		symbol, storedAmount, storedQuotaPerUnit, amountOK = siteSyncAmount(
			data.user, quotaPerUnit, currencyType, customSymbol, customRate, usdRate,
		)
		conversionOK = amountOK
	}
	updates := siteSyncUpdates(cfg, data.user, siteName, tokenGroup, effectiveGroup, ratio,
		storedAmount, storedQuotaPerUnit, symbol, token, statusErr, noticeErr, enrichmentErr,
		conversionOK, announcementsOK, noticeOK, now)
	return s.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		return persistSiteSyncSnapshot(tx, id, cfg, updates, siteName, token,
			announcementsOK, noticeOK, announcements, notice, now)
	})
}
func (c *SiteInfoSyncCoordinator) storeSiteFailure(ctx context.Context, cfg models.GroupSiteConfig, message string) error {
	now := c.service.now().UTC().UnixMilli()
	return c.service.db.WithContext(ctx).Model(&models.GroupSiteConfig{}).Where("group_id = ? AND config_version = ?", cfg.GroupID, cfg.ConfigVersion).Updates(map[string]any{"status": "error", "last_error": message, "last_attempt_at_ms": now, "updated_at_ms": now, "announcement_status": "error", "notice_status": "error", "announcement_last_error": message, "notice_last_error": message}).Error
}
